"""Additional investigation, auth, monitor, and assistant routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.db import AssistantMessage, CaseRecord, DatasetRecord, RunRecord, UserRecord, get_session, utcnow
from app.ml.decision import transaction_decision
from app.services.assistant import SUGGESTIONS, answer, rate_limited
from app.services.llm import assistant_status
from app.services.auth import current_user, issue_token, require_role, verify_password
from app.services.cases import build_case
from app.services.detection import load_run_result
from app.services.policy import current_hold_threshold, policy_payload, save_hold_threshold
from app.services.store import load_transactions, new_id
from app.db import AuditRecord

router = APIRouter(prefix="/api")


class LoginRequest(BaseModel):
    username: str
    password: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class CaseUpdate(BaseModel):
    status: str | None = None
    assignee: str | None = None
    notes: str | None = None


@router.get("/auth/status")
def auth_status(request: Request):
    user = current_user(request)
    return {"auth_required": settings.auth_required, "user": user, "hold_threshold": current_hold_threshold()}


@router.post("/auth/login")
def login(payload: LoginRequest, session: Session = Depends(get_session)):
    user = session.query(UserRecord).filter(UserRecord.username == payload.username).one_or_none()
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    return {"token": issue_token(user.username, user.role), "username": user.username, "role": user.role}


@router.get("/runs/{run_id}/transactions")
def monitor_transactions(
    run_id: str,
    q: str | None = None,
    decision: str | None = None,
    start: str | None = None,
    end: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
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
        row = {
            "transaction_id": item["transaction_id"],
            "timestamp": item["timestamp"],
            "source_account": item["source_account"],
            "destination_account": item["destination_account"],
            "amount": item["amount"],
            **verdict,
            "reason": (
                f"Recommendation uses the higher account score {verdict['risk_score']:.3f}. "
                "Account scores are not a transaction-level model prediction."
            ),
        }
        if q and q.lower() not in " ".join(str(row[key]) for key in ("transaction_id", "source_account", "destination_account")).lower():
            continue
        if decision and row["decision"] != decision:
            continue
        if start and str(row["timestamp"]) < start:
            continue
        if end and str(row["timestamp"]) > end:
            continue
        rows.append(row)
    rows.sort(key=lambda row: str(row["timestamp"]), reverse=True)
    offset = (page - 1) * page_size
    return {
        "run_id": run_id,
        "total": len(rows),
        "page": page,
        "page_size": page_size,
        "items": rows[offset : offset + page_size],
        "note": "This monitor reviews stored transactions. It does not intercept live bank payments.",
    }


def _case_record(session: Session, run: RunRecord, ring_id: str) -> CaseRecord:
    record = session.query(CaseRecord).filter(CaseRecord.run_id == run.id, CaseRecord.ring_id == ring_id).one_or_none()
    if record is None:
        record = CaseRecord(id=new_id("case"), run_id=run.id, ring_id=ring_id, status="open", created_at=utcnow(), updated_at=utcnow())
        session.add(record)
        session.commit()
        session.refresh(record)
    return record


@router.get("/cases")
def list_investigation_cases(session: Session = Depends(get_session)):
    run = session.query(RunRecord).filter(RunRecord.status == "succeeded").order_by(RunRecord.created_at.desc()).first()
    if run is None:
        return {"items": []}
    result = load_run_result(run)
    items = []
    for ring in result.get("rings") or []:
        stored = _case_record(session, run, ring["ring_id"])
        detail = build_case(session, run, ring["ring_id"])
        items.append(
            {
                "id": stored.id,
                "run_id": run.id,
                "ring_id": ring["ring_id"],
                "status": stored.status,
                "assignee": stored.assignee,
                "notes": stored.notes,
                "risk_score": ring.get("risk_score"),
                "classification": ring.get("classification"),
                "accounts": ring["accounts"],
                "created_at": stored.created_at,
                "updated_at": stored.updated_at,
                "evidence_summary": (detail or {}).get("cashout_note"),
            }
        )
    return {"items": items}


@router.post("/cases/{case_id}")
def update_case(case_id: str, payload: CaseUpdate, request: Request, session: Session = Depends(get_session)):
    require_role(request, "investigator")
    record = session.get(CaseRecord, case_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    allowed = {"open", "under_investigation", "confirmed", "dismissed", "closed"}
    if payload.status:
        if payload.status not in allowed:
            raise HTTPException(status_code=422, detail="Unsupported case status.")
        record.status = payload.status
    if payload.assignee is not None:
        record.assignee = payload.assignee[:80]
    if payload.notes is not None:
        record.notes = payload.notes
    record.updated_at = utcnow()
    session.add(
        AuditRecord(
            id=new_id("aud"),
            run_id=record.run_id,
            action="case_update",
            actor=require_role(request, "investigator")["username"],
            notes=f"{record.ring_id} status {record.status}",
            snapshot_json='{"case_id": "%s"}' % record.id,
        )
    )
    session.commit()
    return {"id": record.id, "status": record.status, "assignee": record.assignee, "notes": record.notes, "updated_at": record.updated_at}


@router.post("/cases/{case_id}/notes")
def add_case_note(case_id: str, payload: CaseUpdate, request: Request, session: Session = Depends(get_session)):
    require_role(request, "investigator")
    record = session.get(CaseRecord, case_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    if not payload.notes:
        raise HTTPException(status_code=422, detail="A note is required.")
    record.notes = payload.notes
    record.updated_at = utcnow()
    session.add(
        AuditRecord(
            id=new_id("aud"),
            run_id=record.run_id,
            action="case_note",
            actor=require_role(request, "investigator")["username"],
            notes=payload.notes[:500],
            snapshot_json='{"case_id": "%s"}' % record.id,
        )
    )
    session.commit()
    return {"id": record.id, "notes": record.notes, "updated_at": record.updated_at}


@router.get("/policy")
def read_policy():
    return policy_payload()


@router.post("/policy")
def update_policy(payload: dict, request: Request):
    require_role(request, "admin")
    try:
        save_hold_threshold(float(payload.get("hold_threshold")))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return policy_payload()


@router.get("/assistant/status")
def assistant_status_route():
    return assistant_status()


@router.post("/assistant/chat")
def assistant_chat(payload: ChatRequest, request: Request, session: Session = Depends(get_session)):
    client = request.client.host if request.client else "unknown"
    if rate_limited(client):
        raise HTTPException(status_code=429, detail="Assistant rate limit reached. Try again shortly.")
    try:
        return answer(session, payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/assistant/history")
def assistant_history(session: Session = Depends(get_session)):
    rows = session.query(AssistantMessage).order_by(AssistantMessage.created_at.asc()).limit(100).all()
    status = assistant_status()
    return {
        "suggestions": SUGGESTIONS,
        "llm_configured": status["llm_configured"],
        "mode": status["mode"],
        "items": [{"id": row.id, "role": row.role, "content": row.content, "created_at": row.created_at} for row in rows],
    }


@router.delete("/assistant/history")
def clear_assistant_history(request: Request, session: Session = Depends(get_session)):
    require_role(request, "investigator")
    session.query(AssistantMessage).delete()
    session.commit()
    return {"cleared": True}
