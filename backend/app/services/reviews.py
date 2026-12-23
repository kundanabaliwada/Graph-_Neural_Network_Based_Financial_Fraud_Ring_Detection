"""Carry investigator decisions only when the transaction data is identical."""

from __future__ import annotations

from app.db import AlertRecord, DatasetRecord

REVIEWED_STATUSES = {"confirmed", "dismissed"}


def _has_review(alert: AlertRecord) -> bool:
    return alert.status in REVIEWED_STATUSES or bool((alert.notes or "").strip())


def find_prior_review(session, account_id: str, content_hash: str, *, same_data: bool, exclude_alert_id: str | None = None) -> AlertRecord | None:
    if not content_hash:
        return None
    query = (
        session.query(AlertRecord)
        .join(DatasetRecord, DatasetRecord.id == AlertRecord.dataset_id)
        .filter(AlertRecord.account_id == account_id)
    )
    if same_data:
        query = query.filter(DatasetRecord.content_hash == content_hash)
    else:
        query = query.filter(DatasetRecord.content_hash != content_hash, DatasetRecord.content_hash != "")
    if exclude_alert_id:
        query = query.filter(AlertRecord.id != exclude_alert_id)
    rows = query.order_by(AlertRecord.updated_at.desc(), AlertRecord.created_at.desc()).all()
    for row in rows:
        if _has_review(row):
            return row
    return None


def review_fields(session, alert: AlertRecord) -> dict:
    dataset = session.get(DatasetRecord, alert.dataset_id)
    content_hash = dataset.content_hash if dataset is not None else ""
    hint = None
    if not alert.previous_alert_id:
        earlier = find_prior_review(
            session,
            alert.account_id,
            content_hash,
            same_data=False,
            exclude_alert_id=alert.id,
        )
        if earlier is not None:
            hint = {
                "alert_id": earlier.id,
                "status": earlier.status,
                "notes": earlier.notes,
                "run_id": earlier.run_id,
                "created_at": earlier.created_at,
            }
    previous = session.get(AlertRecord, alert.previous_alert_id) if alert.previous_alert_id else None
    return {
        "content_hash": content_hash,
        "previous_alert_id": alert.previous_alert_id,
        "previously_reviewed": bool(alert.previous_alert_id),
        "previous_status": previous.status if previous is not None else None,
        "history_hint": hint,
    }
