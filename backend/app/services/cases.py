"""Ring-level investigation cases built from stored run results."""

from __future__ import annotations

from app.db import AlertRecord, DatasetRecord, RunRecord
from app.services.detection import load_run_result
from app.services.store import load_transactions

CASHOUT_NOTE = (
    "Likely cash-out accounts are an inference from transfers that leave the ring. "
    "They are not a finding of fraud or guilt."
)


def list_cases(session, run: RunRecord) -> list[dict]:
    result = load_run_result(run)
    alerts = session.query(AlertRecord).filter(AlertRecord.run_id == run.id).all()
    by_account = {alert.account_id: alert for alert in alerts}
    cases = []
    for ring in result.get("rings") or []:
        members = ring["accounts"]
        statuses = [by_account[account].status for account in members if account in by_account]
        cases.append(
            {
                "ring_id": ring["ring_id"],
                "run_id": run.id,
                "size": ring["size"],
                "accounts": members,
                "open_alerts": sum(1 for status in statuses if status == "open"),
                "reviewed_alerts": sum(1 for status in statuses if status != "open"),
            }
        )
    return cases


def build_case(session, run: RunRecord, ring_id: str) -> dict | None:
    result = load_run_result(run)
    ring = next((item for item in result.get("rings") or [] if item["ring_id"] == ring_id), None)
    if ring is None:
        return None
    dataset = session.get(DatasetRecord, run.dataset_id)
    transactions = load_transactions(dataset)
    members = list(ring["accounts"])
    member_set = set(members)
    score_key = "graphsage_score" if run.model_name == "graphsage" else "baseline_score"
    scores = {row["account_id"]: row.get(score_key) for row in result["scores"]}
    alerts = (
        session.query(AlertRecord)
        .filter(AlertRecord.run_id == run.id, AlertRecord.account_id.in_(members))
        .all()
    )
    by_account = {alert.account_id: alert for alert in alerts}

    inside = transactions[
        transactions["source_account"].isin(member_set) & transactions["destination_account"].isin(member_set)
    ].sort_values(["timestamp", "transaction_id"])
    timeline = [
        {
            "transaction_id": row.transaction_id,
            "timestamp": row.timestamp,
            "source_account": row.source_account,
            "destination_account": row.destination_account,
            "amount": float(row.amount),
            "device_id": row.device_id,
        }
        for row in inside.itertuples(index=False)
    ]

    shared_devices = []
    member_tx = transactions[transactions["source_account"].isin(member_set)]
    for device, group in member_tx.groupby("device_id"):
        users = sorted(set(group["source_account"]))
        if len(users) > 1:
            shared_devices.append({"device_id": device, "accounts": users})

    outbound = transactions[
        transactions["source_account"].isin(member_set) & ~transactions["destination_account"].isin(member_set)
    ]
    cashout = []
    if not outbound.empty:
        totals = outbound.groupby("source_account")["amount"].sum().sort_values(ascending=False)
        for account, amount in totals.head(3).items():
            cashout.append({"account_id": account, "outbound_amount": float(amount)})

    return {
        "ring_id": ring_id,
        "run_id": run.id,
        "classification": ring.get("classification", "connected_community"),
        "ring_risk_score": ring.get("risk_score"),
        "finding": ring.get("finding", "Connectivity alone is not a confirmed fraud finding."),
        "members": [
            {
                "account_id": account,
                "risk_score": None if scores.get(account) is None else float(scores[account]),
                "alert_id": by_account[account].id if account in by_account else None,
                "status": by_account[account].status if account in by_account else "unflagged",
                "notes": by_account[account].notes if account in by_account else "",
            }
            for account in members
        ],
        "money_moved": float(inside["amount"].sum()) if not inside.empty else 0.0,
        "timeline": timeline,
        "shared_devices": shared_devices,
        "likely_cashout": cashout,
        "cashout_note": CASHOUT_NOTE,
        "disclaimer": (
            "This case is an investigative lead. Confirming or dismissing it records a review. "
            "It does not block accounts or move money."
        ),
    }


def decide_case(session, run: RunRecord, ring_id: str, decision: str, notes: str, overrides: dict[str, str], actor: str) -> dict:
    case = build_case(session, run, ring_id)
    if case is None:
        raise KeyError(ring_id)
    from app.db import AuditRecord, utcnow
    from app.services.store import new_id
    import json

    updated = []
    for member in case["members"]:
        if not member["alert_id"]:
            continue
        alert = session.get(AlertRecord, member["alert_id"])
        chosen = overrides.get(alert.account_id, decision)
        if chosen not in {"confirmed", "dismissed"}:
            raise ValueError(f"Override for {alert.account_id} must be confirmed or dismissed.")
        previous = alert.status
        alert.status = chosen
        if notes:
            alert.notes = notes
        alert.updated_at = utcnow()
        session.add(
            AuditRecord(
                id=new_id("aud"),
                alert_id=alert.id,
                run_id=run.id,
                action=chosen,
                actor=actor[:80],
                notes=notes,
                snapshot_json=json.dumps(
                    {
                        "previous_status": previous,
                        "ring_id": ring_id,
                        "case_decision": decision,
                        "override": alert.account_id in overrides,
                        "risk_score": alert.risk_score,
                    }
                ),
                created_at=utcnow(),
            )
        )
        updated.append(alert.account_id)
    session.commit()
    refreshed = build_case(session, run, ring_id)
    refreshed["updated_accounts"] = updated
    return refreshed
