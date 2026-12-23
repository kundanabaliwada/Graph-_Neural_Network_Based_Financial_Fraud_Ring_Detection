from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.config import settings
from app.db import AlertRecord, AuditRecord, DatasetRecord, RunRecord, get_session, utcnow
from app.ml.decision import decision_from_score, transaction_decision
from app.ml.metrics import classification_metrics, hard_negative_report, precision_at_k, threshold_sweep
from app.ml.pipeline import graph_payload
from app.ml.ring_eval import evaluate_ring_holdout
from app.schemas import CaseDecisionRequest, DecisionRequest, DemoRequest, DetectionRequest, NoteRequest, RingHoldoutRequest
from app.services.cases import build_case, decide_case, list_cases
from app.services.detection import execute_run, execute_score, load_run_result
from app.services.reviews import review_fields
from app.services.policy import current_hold_threshold
from app.services.store import (
    DatasetValidationError,
    create_demo_dataset,
    create_uploaded_dataset,
    load_accounts,
    load_transactions,
    new_id,
    public_preview,
)

router = APIRouter(prefix="/api")


def _dataset_out(record: DatasetRecord) -> dict:
    return {
        "id": record.id,
        "name": record.name,
        "source": record.source,
        "row_count": record.row_count,
        "account_count": record.account_count,
        "label_status": record.label_status,
        "created_at": record.created_at,
        "validation": json.loads(record.validation_json),
    }


def _run_out(record: RunRecord) -> dict:
    return {
        "id": record.id,
        "dataset_id": record.dataset_id,
        "model_name": record.model_name,
        "model_version": record.model_version,
        "threshold": round(float(record.threshold), 4),
        "seed": record.seed,
        "status": record.status,
        "metrics": json.loads(record.metrics_json or "{}"),
        "error": record.error,
        "created_at": record.created_at,
        "finished_at": record.finished_at,
    }


def _alert_out(record: AlertRecord, session: Session | None = None) -> dict:
    payload = {
        "id": record.id,
        "run_id": record.run_id,
        "dataset_id": record.dataset_id,
        "account_id": record.account_id,
        "ring_id": record.ring_id,
        "risk_score": record.risk_score,
        "threshold": round(float(record.threshold), 4),
        "model_name": record.model_name,
        "model_version": record.model_version,
        "status": record.status,
        **decision_from_score(record.risk_score, record.threshold, current_hold_threshold()),
        "evidence": json.loads(record.evidence_json),
        "notes": record.notes,
        "previous_alert_id": record.previous_alert_id,
        "previously_reviewed": bool(record.previous_alert_id),
        "created_at": record.created_at,
        "updated_at": record.updated_at,
    }
    if session is not None:
        payload.update(review_fields(session, record))
    return payload


@router.get("/health")
def health():
    return {"status": "ok", "service": "NeuroTrace", "time_utc": datetime.now(timezone.utc)}


@router.post("/datasets/demo")
def load_demo(payload: DemoRequest, session: Session = Depends(get_session)):
    if payload.preset not in {"easy", "standard"}:
        raise HTTPException(status_code=422, detail="preset must be easy or standard.")
    record = create_demo_dataset(session, payload.seed, payload.name, payload.preset)
    return _dataset_out(record)


@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...), session: Session = Depends(get_session)):
    filename = (file.filename or "upload.csv").replace("/", "_").replace("\\", "_")
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are accepted.")
    raw = await file.read()
    if len(raw) > settings.max_upload_bytes:
        raise HTTPException(status_code=400, detail=f"File exceeds the {settings.max_upload_bytes} byte limit.")
    if not raw.strip():
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        record = create_uploaded_dataset(session, filename, raw)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=422, detail={"message": "CSV validation failed.", "errors": exc.errors}) from exc
    return _dataset_out(record)


@router.get("/datasets")
def list_datasets(session: Session = Depends(get_session)):
    rows = session.query(DatasetRecord).order_by(DatasetRecord.created_at.desc()).all()
    return [_dataset_out(row) for row in rows]


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, session: Session = Depends(get_session)):
    record = session.get(DatasetRecord, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return _dataset_out(record)


@router.get("/datasets/{dataset_id}/preview")
def preview_dataset(dataset_id: str, limit: int = Query(12, ge=1, le=50), session: Session = Depends(get_session)):
    record = session.get(DatasetRecord, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return public_preview(record, limit)


@router.post("/datasets/{dataset_id}/validate")
def validate_dataset(dataset_id: str, session: Session = Depends(get_session)):
    record = session.get(DatasetRecord, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"dataset_id": dataset_id, "valid": True, "validation": json.loads(record.validation_json)}


@router.post("/datasets/{dataset_id}/ring-holdout")
def ring_holdout(dataset_id: str, payload: RingHoldoutRequest, session: Session = Depends(get_session)):
    record = session.get(DatasetRecord, dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    accounts = load_accounts(record)
    if accounts is None or "ring_id" not in accounts.columns or "account_label" not in accounts.columns:
        raise HTTPException(
            status_code=422,
            detail="Ring holdout needs labeled accounts with ring ids. The demo generator stores those labels. Uploaded files usually do not.",
        )
    ring_ids = accounts["ring_id"].fillna("").astype(str)
    if ring_ids.str.len().eq(0).all() or ring_ids[ring_ids.str.len() > 0].nunique() < 2:
        raise HTTPException(status_code=422, detail="Ring holdout needs at least two fraud rings.")
    transactions = load_transactions(record).drop(columns=["scenario"], errors="ignore")
    try:
        report = evaluate_ring_holdout(transactions, accounts, seed=payload.seed, epochs=settings.graphsage_epochs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "dataset_id": dataset_id,
        "seed": payload.seed,
        "held_out_ring": report["held_out_ring"],
        "graphsage": report["graphsage"],
        "baseline": report["baseline"],
        "graphsage_threshold": report["graphsage_threshold"],
        "baseline_threshold": report["baseline_threshold"],
        "note": (
            "One whole fraud ring was held out of training and validation. Ring ids chose the split and were not model features. "
            "Thresholds were selected on the remaining validation accounts. These figures are not real-world banking accuracy."
        ),
    }


@router.post("/runs")
def create_run(payload: DetectionRequest, session: Session = Depends(get_session)):
    dataset = session.get(DatasetRecord, payload.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        if payload.source_run_id:
            source = session.get(RunRecord, payload.source_run_id)
            if source is None:
                raise HTTPException(status_code=404, detail="Saved run not found.")
            record = execute_score(session, dataset, source, payload.threshold)
        else:
            record = execute_run(session, dataset, payload.model_name, payload.threshold, payload.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Detection failed: {exc}") from exc
    return _run_out(record)


@router.get("/runs")
def list_runs(session: Session = Depends(get_session)):
    rows = session.query(RunRecord).order_by(RunRecord.created_at.desc()).all()
    return [_run_out(row) for row in rows]


@router.get("/runs/{run_id}")
def get_run(run_id: str, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return _run_out(record)


@router.get("/runs/{run_id}/metrics")
def run_metrics(run_id: str, threshold: float | None = Query(None, ge=0, le=1), session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    result = load_run_result(record)
    if result.get("scoring_only") or not result.get("comparison"):
        return {
            "run_id": run_id,
            "operating_threshold": record.threshold,
            "comparison": None,
            "split": None,
            "scoring_only": True,
            "assumptions": result.get("assumptions"),
            "note": "This run scored accounts with a saved model. Precision and recall are not reported.",
        }
    if threshold is None:
        return {
            "run_id": run_id,
            "operating_threshold": record.threshold,
            "comparison": result["comparison"],
            "split": result["split"],
            "assumptions": result["assumptions"],
            "note": "Reported test metrics use the threshold selected on validation data. Synthetic metrics are not real-world banking accuracy.",
        }

    import numpy as np

    def rescore(model_key: str) -> dict:
        scores = result["scores"]
        test = [row for row in scores if row["split"] == "test" and row["label"] is not None]
        y = np.array([row["label"] for row in test])
        s = np.array([row[model_key] for row in test])
        metrics = classification_metrics(y, s, threshold)
        metrics["precision_at_k"] = precision_at_k(y, s, max(int(y.sum()), 1))
        metrics["precision_at_10"] = precision_at_k(y, s, 10)
        predicted = {row["account_id"] for row in test if row[model_key] >= threshold}
        hard = {row["account_id"] for row in test if row["is_hard_negative"]}
        metrics["hard_negatives"] = hard_negative_report([row["account_id"] for row in test], predicted, hard)
        metrics["threshold_sweep"] = threshold_sweep(y, s)
        return metrics

    return {
        "run_id": run_id,
        "threshold": threshold,
        "split": "test",
        "graphsage": rescore("graphsage_score"),
        "baseline": rescore("baseline_score"),
        "note": "This sweep is computed on held-out test scores for inspection. The operating threshold was selected on validation data.",
    }


@router.get("/runs/{run_id}/threshold-sweep")
def threshold_sweep_endpoint(run_id: str, split: str = Query("validation"), session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    if split not in {"validation", "test"}:
        raise HTTPException(status_code=400, detail="split must be validation or test.")
    result = load_run_result(record)
    if result.get("scoring_only") or not result.get("comparison"):
        return {
            "run_id": run_id,
            "split": split,
            "graphsage": [],
            "baseline": [],
            "scoring_only": True,
            "note": "Threshold sweeps are unavailable for scoring-only runs because precision and recall are not reported.",
        }
    import numpy as np

    rows = [row for row in result["scores"] if row["split"] == split and row["label"] is not None]
    y = np.array([row["label"] for row in rows])
    return {
        "run_id": run_id,
        "split": split,
        "graphsage": threshold_sweep(y, np.array([row["graphsage_score"] for row in rows])),
        "baseline": threshold_sweep(y, np.array([row["baseline_score"] for row in rows])),
        "note": "Validation sweeps support threshold selection. Test sweeps are reported after the fact and are not used to choose the operating threshold.",
    }


@router.get("/runs/{run_id}/graph")
def run_graph(
    run_id: str,
    ring_id: str | None = None,
    min_amount: float | None = Query(None, ge=0),
    node_types: str | None = None,
    start: str | None = None,
    end: str | None = None,
    min_risk: float | None = Query(None, ge=0, le=1),
    session: Session = Depends(get_session),
):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    dataset = session.get(DatasetRecord, record.dataset_id)
    result = load_run_result(record)
    types = [item.strip() for item in node_types.split(",")] if node_types else None
    payload = graph_payload(
        load_transactions(dataset),
        result["scores"],
        record.model_name,
        record.threshold,
        ring_id=ring_id,
        min_amount=min_amount,
        node_types=types,
        stored_rings=result["rings"],
        start=start,
        end=end,
        min_risk=min_risk,
    )
    payload["rings_summary"] = result["rings"]
    return payload


@router.get("/runs/{run_id}/accounts/{account_id}")
def account_detail(run_id: str, account_id: str, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    result = load_run_result(record)
    score = next((row for row in result["scores"] if row["account_id"] == account_id), None)
    if score is None:
        raise HTTPException(status_code=404, detail="Account not found in this run.")
    evidence = next((item for item in result["evidence"] if item["account_id"] == account_id), None)
    dataset = session.get(DatasetRecord, record.dataset_id)
    tx = load_transactions(dataset)
    related = tx[(tx["source_account"] == account_id) | (tx["destination_account"] == account_id)]
    score_key = "graphsage_score" if record.model_name == "graphsage" else "baseline_score"
    account_score = float(score[score_key] or 0.0)
    verdict = decision_from_score(account_score, record.threshold, current_hold_threshold())
    scores = {row["account_id"]: float(row[score_key] or 0.0) for row in result["scores"]}
    transactions = []
    for item in related.head(40).fillna("").to_dict(orient="records"):
        tx_verdict = transaction_decision(
            scores.get(item["source_account"], 0.0),
            scores.get(item["destination_account"], 0.0),
            record.threshold,
            current_hold_threshold(),
        )
        public = {key: value for key, value in item.items() if key not in {"is_fraud", "scenario"}}
        transactions.append({**public, **tx_verdict})
    public_score = {key: value for key, value in score.items() if key != "label"}
    return {
        "account": {**public_score, **verdict},
        "evidence": evidence,
        "transactions": transactions,
    }


@router.get("/runs/{run_id}/decisions")
def run_decisions(
    run_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    decision: str | None = None,
    session: Session = Depends(get_session),
):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    dataset = session.get(DatasetRecord, record.dataset_id)
    result = load_run_result(record)
    score_key = "graphsage_score" if record.model_name == "graphsage" else "baseline_score"
    scores = {row["account_id"]: float(row[score_key] or 0.0) for row in result["scores"]}
    rows = []
    for item in load_transactions(dataset).to_dict(orient="records"):
        verdict = transaction_decision(
            scores.get(item["source_account"], 0.0),
            scores.get(item["destination_account"], 0.0),
            record.threshold,
            current_hold_threshold(),
        )
        rows.append(
            {
                "transaction_id": item["transaction_id"],
                "timestamp": item["timestamp"],
                "source_account": item["source_account"],
                "destination_account": item["destination_account"],
                "amount": item["amount"],
                **verdict,
            }
        )
    blocked_rows = [row for row in rows if row["decision"] == "BLOCK"]
    held_rows = [row for row in rows if row["decision"] == "HOLD"]
    allowed_rows = [row for row in rows if row["decision"] == "ALLOWED"]
    blocked = len(blocked_rows)
    held = len(held_rows)
    allowed = len(allowed_rows)
    order = {"BLOCK": 0, "HOLD": 1, "ALLOWED": 2}
    rows.sort(key=lambda row: (order.get(row["decision"], 3), str(row["timestamp"]), row["transaction_id"]))
    if decision in {"BLOCK", "HOLD", "ALLOWED"}:
        rows = [row for row in rows if row["decision"] == decision]
    start = (page - 1) * page_size
    return {
        "run_id": run_id,
        "threshold": round(float(record.threshold), 4),
        "blocked": blocked,
        "held": held,
        "allowed": allowed,
        "total": len(rows),
        "page": page,
        "page_size": page_size,
        "items": rows[start : start + page_size],
        "blocked_items": blocked_rows[:8],
        "held_items": held_rows[:8],
        "allowed_items": allowed_rows[:8],
        "summary": (
            f"Fraud detected on {blocked} transactions. BLOCK. "
            f"{held} transactions are on HOLD for manual investigation. "
            f"{allowed} transactions are ALLOWED. The transaction is clear."
        ),
        "recommendation_note": "ALLOW, HOLD, and BLOCK are prototype recommendations from account scores. They do not authorize or stop a payment.",
    }


@router.get("/runs/{run_id}/paths")
def suspicious_path(run_id: str, account_id: str, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    result = load_run_result(record)
    evidence = next((item for item in result["evidence"] if item["account_id"] == account_id), None)
    if evidence is None:
        raise HTTPException(status_code=404, detail="No flagged path evidence for this account.")
    return {"account_id": account_id, "paths": evidence["suspicious_paths"], "ring_accounts": evidence["ring_accounts"]}


@router.get("/runs/{run_id}/cases")
def run_cases(run_id: str, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"run_id": run_id, "items": list_cases(session, record)}


@router.get("/runs/{run_id}/cases/{ring_id}")
def run_case(run_id: str, ring_id: str, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    case = build_case(session, record, ring_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Ring case not found.")
    return case


@router.post("/runs/{run_id}/cases/{ring_id}/decision")
def decide_ring_case(run_id: str, ring_id: str, payload: CaseDecisionRequest, session: Session = Depends(get_session)):
    record = session.get(RunRecord, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    try:
        return decide_case(session, record, ring_id, payload.decision, payload.notes, payload.overrides, payload.actor)
    except KeyError:
        raise HTTPException(status_code=404, detail="Ring case not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/alerts")
def list_alerts(
    status: str | None = None,
    q: str | None = None,
    sort: str = Query("risk_score"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    run_id: str | None = None,
    session: Session = Depends(get_session),
):
    query = session.query(AlertRecord)
    if run_id:
        query = query.filter(AlertRecord.run_id == run_id)
    if status:
        query = query.filter(AlertRecord.status == status)
    if q:
        like = f"%{q}%"
        query = query.filter((AlertRecord.account_id.like(like)) | (AlertRecord.ring_id.like(like)) | (AlertRecord.id.like(like)))
    if sort == "created_at":
        query = query.order_by(AlertRecord.created_at.desc(), AlertRecord.risk_score.desc(), AlertRecord.account_id.asc())
    else:
        query = query.order_by(AlertRecord.risk_score.desc(), AlertRecord.account_id.asc())
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size, "items": [_alert_out(row, session) for row in rows]}


@router.get("/alerts/{alert_id}")
def get_alert(alert_id: str, session: Session = Depends(get_session)):
    record = session.get(AlertRecord, alert_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    events = (
        session.query(AuditRecord)
        .filter(AuditRecord.alert_id == alert_id)
        .order_by(AuditRecord.created_at.asc())
        .all()
    )
    payload = _alert_out(record, session)
    payload["audit"] = [
        {
            "id": event.id,
            "action": event.action,
            "actor": event.actor,
            "notes": event.notes,
            "created_at": event.created_at,
            "snapshot": json.loads(event.snapshot_json or "{}"),
        }
        for event in events
    ]
    return payload


@router.post("/alerts/{alert_id}/decision")
def decide_alert(alert_id: str, payload: DecisionRequest, session: Session = Depends(get_session)):
    record = session.get(AlertRecord, alert_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    previous = record.status
    record.status = payload.decision
    if payload.notes:
        record.notes = payload.notes
    record.updated_at = utcnow()
    session.add(
        AuditRecord(
            id=new_id("aud"),
            alert_id=record.id,
            run_id=record.run_id,
            action=payload.decision,
            actor=payload.actor[:80],
            notes=payload.notes,
            snapshot_json=json.dumps(
                {
                    "previous_status": previous,
                    "risk_score": record.risk_score,
                    "threshold": record.threshold,
                    "evidence": json.loads(record.evidence_json),
                }
            ),
            created_at=utcnow(),
        )
    )
    session.commit()
    session.refresh(record)
    return _alert_out(record, session)


@router.post("/alerts/{alert_id}/notes")
def add_note(alert_id: str, payload: NoteRequest, session: Session = Depends(get_session)):
    record = session.get(AlertRecord, alert_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Alert not found.")
    record.notes = payload.notes
    record.updated_at = utcnow()
    session.add(
        AuditRecord(
            id=new_id("aud"),
            alert_id=record.id,
            run_id=record.run_id,
            action="note_added",
            actor=payload.actor[:80],
            notes=payload.notes,
            snapshot_json=json.dumps({"status": record.status, "risk_score": record.risk_score}),
            created_at=utcnow(),
        )
    )
    session.commit()
    return _alert_out(record, session)


@router.get("/audit")
def list_audit(page: int = Query(1, ge=1), page_size: int = Query(30, ge=1, le=100), session: Session = Depends(get_session)):
    query = session.query(AuditRecord).order_by(AuditRecord.created_at.desc())
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [
            {
                "id": row.id,
                "alert_id": row.alert_id,
                "run_id": row.run_id,
                "action": row.action,
                "actor": row.actor,
                "notes": row.notes,
                "created_at": row.created_at,
                "snapshot": json.loads(row.snapshot_json or "{}"),
            }
            for row in rows
        ],
    }


@router.get("/overview")
def overview(session: Session = Depends(get_session)):
    datasets = session.query(DatasetRecord).count()
    latest_run = session.query(RunRecord).filter(RunRecord.status == "succeeded").order_by(RunRecord.created_at.desc()).first()
    latest_dataset = None
    if latest_run:
        latest_dataset = session.get(DatasetRecord, latest_run.dataset_id)
    if latest_dataset is None:
        latest_dataset = session.query(DatasetRecord).order_by(DatasetRecord.created_at.desc()).first()
    alert_query = session.query(AlertRecord)
    if latest_run:
        alert_query = alert_query.filter(AlertRecord.run_id == latest_run.id)
    alerts = alert_query.all()
    open_alerts = [a for a in alerts if a.status == "open"]
    high_risk = [a for a in open_alerts if a.risk_score >= 0.8]
    recent = alert_query.order_by(AlertRecord.created_at.desc()).limit(6).all()
    distribution = {"low": 0, "medium": 0, "high": 0}
    performance = None
    comparison_chart = []
    volume = []
    high_risk_accounts = []
    rings = 0
    flagged = 0
    blocked_transactions = 0
    held_transactions = 0
    allowed_transactions = 0
    decision_summary = "Run detection to see whether each transaction is blocked or allowed."
    transactions = latest_dataset.row_count if latest_dataset else 0
    accounts = latest_dataset.account_count if latest_dataset else 0
    if latest_run and latest_dataset:
        result = load_run_result(latest_run)
        rings = len(result["rings"])
        flagged = len(result["flagged_accounts"])
        score_key = "graphsage_score" if latest_run.model_name == "graphsage" else "baseline_score"
        score_map = {row["account_id"]: float(row[score_key] or 0.0) for row in result["scores"]}
        frame = load_transactions(latest_dataset)
        for item in frame.itertuples(index=False):
            verdict = transaction_decision(
                score_map.get(item.source_account, 0.0),
                score_map.get(item.destination_account, 0.0),
                latest_run.threshold,
                current_hold_threshold(),
            )
            if verdict["decision"] == "BLOCK":
                blocked_transactions += 1
            elif verdict["decision"] == "HOLD":
                held_transactions += 1
            else:
                allowed_transactions += 1
        if not frame.empty:
            dated = frame.copy()
            dated["day"] = dated["timestamp"].astype(str).str.slice(0, 10)
            grouped = dated.groupby("day").agg(count=("transaction_id", "count"), amount=("amount", "sum")).reset_index()
            volume = [
                {"day": str(row.day), "count": int(row.count), "amount": round(float(row.amount), 2)}
                for row in grouped.itertuples(index=False)
            ]
        decision_summary = (
            f"Fraud detected on {blocked_transactions} transactions. BLOCK. "
            f"{held_transactions} transactions are on HOLD for manual investigation. "
            f"{allowed_transactions} transactions are ALLOWED. The transaction is clear."
        )
    if latest_run:
        result = load_run_result(latest_run)
        rings = len(result["rings"])
        flagged = len(result["flagged_accounts"])
        key = "graphsage_score" if latest_run.model_name == "graphsage" else "baseline_score"
        for row in result["scores"]:
            score = row[key]
            if score is None:
                continue
            if score >= 0.8:
                distribution["high"] += 1
            elif score >= 0.5:
                distribution["medium"] += 1
            else:
                distribution["low"] += 1
        comparison = result.get("comparison")
        if comparison:
            model_key = "graphsage" if latest_run.model_name == "graphsage" else "baseline"
            test = comparison[model_key]["test"]
            performance = {
                "model_name": latest_run.model_name,
                "precision": test["precision"],
                "recall": test["recall"],
                "f1": test["f1"],
                "pr_auc": test["pr_auc"],
                "roc_auc": test.get("roc_auc"),
                "threshold": comparison[model_key]["validation_threshold"],
            }
            for name, label in (("graphsage", "GraphSAGE"), ("baseline", "Random Forest")):
                block = comparison[name]["test"]
                comparison_chart.append(
                    {
                        "model": label,
                        "precision": block["precision"],
                        "recall": block["recall"],
                        "f1": block["f1"],
                        "pr_auc": block["pr_auc"],
                        "roc_auc": block.get("roc_auc"),
                        "split": "held-out test",
                    }
                )
        ranked = sorted(result["scores"], key=lambda row: float(row[key] or 0.0), reverse=True)
        high_risk_accounts = [
            {"account_id": row["account_id"], "risk_score": float(row[key] or 0.0)}
            for row in ranked[:6]
        ]
    return {
        "datasets": datasets,
        "accounts": accounts,
        "transactions": transactions,
        "flagged_accounts": flagged,
        "blocked_transactions": blocked_transactions,
        "held_transactions": held_transactions,
        "allowed_transactions": allowed_transactions,
        "pending_alerts": len(open_alerts),
        "decision_summary": decision_summary,
        "suspicious_rings": rings,
        "high_risk_alerts": len(high_risk),
        "open_alerts": len(open_alerts),
        "model_status": latest_run.status if latest_run else "idle",
        "latest_run_id": latest_run.id if latest_run else None,
        "latest_dataset_id": latest_dataset.id if latest_dataset else None,
        "risk_distribution": distribution,
        "recent_alerts": [_alert_out(row, session) for row in recent],
        "performance": performance,
        "comparison_chart": comparison_chart,
        "volume": volume,
        "high_risk_accounts": high_risk_accounts,
        "alert_status": {
            "open": sum(1 for row in alerts if row.status == "open"),
            "confirmed": sum(1 for row in alerts if row.status == "confirmed"),
            "dismissed": sum(1 for row in alerts if row.status == "dismissed"),
        },
        "latest_runs": [
            {"id": row.id, "model_name": row.model_name, "status": row.status, "created_at": row.created_at}
            for row in session.query(RunRecord).order_by(RunRecord.created_at.desc()).limit(5).all()
        ],
        "dataset_status": None
        if latest_dataset is None
        else {
            "id": latest_dataset.id,
            "name": latest_dataset.name,
            "rows": latest_dataset.row_count,
            "label_status": latest_dataset.label_status,
        },
        "disclaimer": (
            "This latest run scored accounts with a saved model. Precision and recall are not reported."
            if latest_run and performance is None and json.loads(latest_run.metrics_json or "{}").get("scoring_only")
            else "Metrics come from the latest completed run on labeled held-out accounts. Synthetic results are not real-world banking accuracy."
        ),
    }


@router.get("/about")
def about():
    return {
        "name": "NeuroTrace",
        "subtitle": "Graph Neural Network-Based Financial Fraud Ring Detection and Investigation Platform",
        "model": {
            "gnn": "GraphSAGE, 2 layers, PyTorch Geometric",
            "baseline": "Random Forest on the same account features",
            "hidden_channels": settings.graphsage_hidden,
            "epochs": settings.graphsage_epochs,
            "seed_default": settings.default_seed,
        },
        "responsible_use": (
            "NeuroTrace is a prototype decision-support tool. Synthetic labels and model "
            "outputs are not proof of fraud. Require human review before any real-world action. "
            "Displayed results say Fraud detected. BLOCK., HOLD. The transaction requires manual investigation., "
            "or ALLOWED. The transaction is clear. Those sentences are review recommendations. "
            "The system does not block accounts or move money."
        ),
    }
