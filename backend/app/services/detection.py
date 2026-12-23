from __future__ import annotations

import json
from pathlib import Path

from app.config import settings
from app.db import AlertRecord, AuditRecord, RunRecord, utcnow
from app.ml.pipeline import derive_account_labels, expected_model_version, run_detection, score_with_saved_model
from app.services.reviews import find_prior_review
from app.services.store import load_accounts, load_transactions, new_id


def execute_run(session, dataset, model_name: str, threshold: float | None, seed: int) -> RunRecord:
    run_id = new_id("run")
    artifact_dir = settings.data_dir / "runs" / run_id
    record = RunRecord(
        id=run_id,
        dataset_id=dataset.id,
        model_name=model_name,
        model_version=expected_model_version(model_name),
        threshold=threshold if threshold is not None else 0.5,
        seed=seed,
        status="running",
        artifact_dir=str(artifact_dir),
        created_at=utcnow(),
    )
    session.add(record)
    session.commit()

    try:
        transactions = load_transactions(dataset)
        accounts = load_accounts(dataset)
        hard_negatives = None
        labels = None
        if accounts is not None and "account_label" in accounts.columns:
            labels = accounts[["account_id", "account_label"]].copy()
            if "is_hard_negative" in accounts.columns:
                hard_negatives = set(accounts.loc[accounts["is_hard_negative"] == 1, "account_id"])
        else:
            labels = derive_account_labels(transactions)

        result = run_detection(
            transactions=transactions.drop(columns=["scenario"], errors="ignore"),
            labels=labels,
            hard_negatives=hard_negatives,
            model_name=model_name,
            seed=seed,
            artifact_dir=artifact_dir,
            requested_threshold=threshold,
        )
        _finish_run(session, record, dataset, result, f"{model_name} run finished")
        session.refresh(record)
        return record
    except Exception as exc:
        record.status = "failed"
        record.error = str(exc)
        record.finished_at = utcnow()
        session.commit()
        raise


def execute_score(session, dataset, source_run: RunRecord, threshold: float | None) -> RunRecord:
    if source_run.status != "succeeded":
        raise ValueError("Scoring needs a successful saved run.")
    run_id = new_id("run")
    artifact_dir = settings.data_dir / "runs" / run_id
    record = RunRecord(
        id=run_id,
        dataset_id=dataset.id,
        model_name=source_run.model_name,
        model_version=source_run.model_version,
        threshold=float(threshold) if threshold is not None else float(source_run.threshold),
        seed=source_run.seed,
        status="running",
        artifact_dir=str(artifact_dir),
        created_at=utcnow(),
    )
    session.add(record)
    session.commit()
    try:
        if source_run.model_version != expected_model_version(source_run.model_name):
            raise ValueError(
                f"Saved model version {source_run.model_version} does not match the current "
                f"{source_run.model_name} version {expected_model_version(source_run.model_name)}."
            )
        transactions = load_transactions(dataset)
        accounts = load_accounts(dataset)
        labels = None
        hard_negatives = None
        if accounts is not None and "account_label" in accounts.columns:
            labels = accounts[["account_id", "account_label"]].copy()
            if "is_hard_negative" in accounts.columns:
                hard_negatives = set(accounts.loc[accounts["is_hard_negative"] == 1, "account_id"])
        else:
            labels = derive_account_labels(transactions)
        result = score_with_saved_model(
            transactions=transactions.drop(columns=["scenario"], errors="ignore"),
            labels=labels,
            hard_negatives=hard_negatives,
            model_name=source_run.model_name,
            source_dir=Path(source_run.artifact_dir),
            artifact_dir=artifact_dir,
            threshold=float(record.threshold),
        )
        result["source_run_id"] = source_run.id
        (artifact_dir / "result.json").write_text(json.dumps(result, default=str))
        _finish_run(session, record, dataset, result, f"Scored with saved run {source_run.id}")
        session.refresh(record)
        return record
    except Exception as exc:
        record.status = "failed"
        record.error = str(exc)
        record.finished_at = utcnow()
        session.commit()
        raise


def _finish_run(session, record: RunRecord, dataset, result: dict, note: str) -> None:
    record.threshold = float(result["threshold"])
    record.status = "succeeded"
    record.metrics_json = json.dumps(
        {
            "comparison": result.get("comparison"),
            "split": result.get("split"),
            "graph_stats": result.get("graph_stats"),
            "assumptions": result.get("assumptions"),
            "validation_selected_threshold": result.get("validation_selected_threshold"),
            "rings": result.get("rings"),
            "flagged_accounts": result.get("flagged_accounts"),
            "scoring_only": bool(result.get("scoring_only")),
            "source_run_id": result.get("source_run_id"),
            "note": result.get("note"),
        }
    )
    record.finished_at = utcnow()
    session.add(
        AuditRecord(
            id=new_id("aud"),
            run_id=record.id,
            action="detection_completed",
            actor="system",
            notes=note,
            snapshot_json=json.dumps({"threshold": record.threshold, "flagged": len(result["flagged_accounts"])}),
            created_at=utcnow(),
        )
    )
    content_hash = dataset.content_hash or ""
    for item in result["evidence"]:
        prior = find_prior_review(session, item["account_id"], content_hash, same_data=True)
        carried = prior is not None
        alert = AlertRecord(
            id=new_id("alt"),
            run_id=record.id,
            dataset_id=dataset.id,
            account_id=item["account_id"],
            ring_id=item.get("ring_id"),
            risk_score=float(item["risk_score"]),
            threshold=float(result["threshold"]),
            model_name=record.model_name,
            model_version=record.model_version,
            status=prior.status if carried else "open",
            evidence_json=json.dumps(item),
            notes=prior.notes if carried else "",
            previous_alert_id=prior.id if carried else None,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        session.add(alert)
        session.add(
            AuditRecord(
                id=new_id("aud"),
                alert_id=alert.id,
                run_id=record.id,
                action="alert_created",
                actor="system",
                notes="Alert opened from detection run",
                snapshot_json=json.dumps({"risk_score": alert.risk_score, "account_id": alert.account_id}),
                created_at=utcnow(),
            )
        )
        if carried:
            session.add(
                AuditRecord(
                    id=new_id("aud"),
                    alert_id=alert.id,
                    run_id=record.id,
                    action="decision_carried",
                    actor="system",
                    notes=f"Carried {prior.status} review from {prior.id}",
                    snapshot_json=json.dumps(
                        {
                            "previous_alert_id": prior.id,
                            "status": prior.status,
                            "notes": prior.notes,
                            "content_hash": content_hash,
                            "account_id": alert.account_id,
                        }
                    ),
                    created_at=utcnow(),
                )
            )
    session.commit()


def load_run_result(record: RunRecord) -> dict:
    path = Path(record.artifact_dir) / "result.json"
    if not path.exists():
        raise FileNotFoundError("Run artifacts are missing.")
    return json.loads(path.read_text())
