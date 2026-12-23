"""Structured investigative evidence. Model scores stay separate from graph context."""

from __future__ import annotations

import networkx as nx
import pandas as pd


DISCLAIMER = (
    "This alert is an investigative lead produced by a prototype model. "
    "It is not a determination of fraud or guilt. A human reviewer must inspect the evidence "
    "before any operational action. NeuroTrace does not block accounts or move money."
)


def connected_rings(projection: nx.Graph, flagged: set[str]) -> dict[str, str]:
    subgraph = projection.subgraph(flagged).copy()
    mapping: dict[str, str] = {}
    components = sorted((sorted(component) for component in nx.connected_components(subgraph)), key=lambda item: item[0])
    for index, component in enumerate(components, start=1):
        ring_id = f"RING-{index:02d}"
        for account in component:
            mapping[account] = ring_id
    return mapping


def suspicious_paths(transactions: pd.DataFrame, accounts: list[str], limit: int = 6) -> list[dict]:
    scoped = transactions[
        transactions["source_account"].isin(accounts) & transactions["destination_account"].isin(accounts)
    ].sort_values(["timestamp", "transaction_id"])
    # Prefer transfers that stay inside the flagged component; those are the investigative path.
    paths = []
    for row in scoped.itertuples(index=False):
        paths.append(
            {
                "transaction_id": row.transaction_id,
                "timestamp": row.timestamp,
                "source_account": row.source_account,
                "destination_account": row.destination_account,
                "amount": float(row.amount),
                "device_id": row.device_id,
                "beneficiary_id": row.beneficiary_id,
                "channel": row.channel,
            }
        )
        if len(paths) >= limit:
            break
    return paths


def build_evidence(
    account_id: str,
    score: float,
    model_name: str,
    threshold: float,
    ring_id: str | None,
    transactions: pd.DataFrame,
    projection: nx.Graph,
    scores: dict[str, float],
    feature_row: dict | None = None,
    feature_reference: dict | None = None,
    baseline_importance: list[dict] | None = None,
) -> dict:
    outbound = transactions[transactions["source_account"] == account_id]
    inbound = transactions[transactions["destination_account"] == account_id]
    related = set(outbound["destination_account"]).union(set(inbound["source_account"]))
    related.discard(account_id)
    devices = sorted(set(outbound["device_id"]))
    beneficiaries = sorted(set(outbound["beneficiary_id"]).union(set(inbound["beneficiary_id"])))

    shared_devices = []
    for device in devices:
        users = sorted(set(transactions.loc[transactions["device_id"] == device, "source_account"]))
        if len(users) > 1:
            shared_devices.append({"device_id": device, "accounts": users})

    neighbors = []
    if account_id in projection:
        for neighbor in projection.neighbors(account_id):
            edge = projection[account_id][neighbor]
            neighbors.append(
                {
                    "account_id": neighbor,
                    "risk_score": float(scores.get(neighbor, 0.0)),
                    "relations": sorted(edge.get("relations", [])),
                    "transfer_amount": float(edge.get("transfer_amount", 0.0)),
                    "transfer_count": int(edge.get("transfer_count", 0)),
                }
            )
    neighbors.sort(key=lambda item: item["risk_score"], reverse=True)

    ring_accounts = [account_id]
    if ring_id:
        flagged = {acc for acc, value in scores.items() if value >= threshold}
        ring_accounts = sorted(acc for acc, rid in connected_rings(projection, flagged).items() if rid == ring_id)
        if account_id not in ring_accounts:
            ring_accounts = [account_id]

    important = (
        pd.concat([outbound, inbound])
        .sort_values("amount", ascending=False)
        .head(6)
    )
    important_txns = [
        {
            "transaction_id": row.transaction_id,
            "timestamp": row.timestamp,
            "source_account": row.source_account,
            "destination_account": row.destination_account,
            "amount": float(row.amount),
            "device_id": row.device_id,
            "beneficiary_id": row.beneficiary_id,
        }
        for row in important.itertuples(index=False)
    ]

    reasons = [
        f"{model_name} assigned risk score {score:.3f} against threshold {threshold:.2f}.",
    ]
    if shared_devices:
        reasons.append(
            f"Account used {len(shared_devices)} device(s) also used by other source accounts."
        )
    if neighbors:
        top = neighbors[0]
        reasons.append(
            f"Highest-scoring connected account in the projection is {top['account_id']} "
            f"(score {top['risk_score']:.3f}). This is supporting graph context, not a causal claim."
        )
    if ring_id:
        reasons.append(f"Account sits in connected review group {ring_id} with {len(ring_accounts)} flagged accounts. Connectivity alone is not a fraud finding.")

    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    account_rows = frame[(frame["source_account"] == account_id) | (frame["destination_account"] == account_id)].dropna(subset=["timestamp"])
    rapid = []
    if len(account_rows) >= 2:
        ordered = account_rows.sort_values("timestamp")
        previous = None
        for row in ordered.itertuples(index=False):
            if previous is not None and (row.timestamp - previous.timestamp) <= pd.Timedelta(hours=6):
                rapid.append(
                    {
                        "transaction_id": row.transaction_id,
                        "timestamp": str(row.timestamp),
                        "source_account": row.source_account,
                        "destination_account": row.destination_account,
                        "amount": float(row.amount),
                    }
                )
            previous = row
    recent_count = 0
    earlier_count = 0
    if len(account_rows):
        cutoff = frame["timestamp"].max()
        recent_count = int((account_rows["timestamp"] >= cutoff - pd.Timedelta(days=3)).sum())
        earlier_count = int(len(account_rows) - recent_count)
        if recent_count >= 3 and recent_count > earlier_count:
            reasons.append(
                f"Recent activity is higher than earlier activity in this observation window: {recent_count} transactions in the last 3 days versus {earlier_count} earlier."
            )
    if rapid:
        reasons.append(f"{len(rapid)} transfers involving this account occurred within 6 hours of the previous transfer.")

    contributions = []
    if feature_row and feature_reference:
        for name, value in feature_row.items():
            reference = float(feature_reference.get(name, 0.0))
            delta = float(value) - reference
            contributions.append({"feature": name, "value": float(value), "reference_median": reference, "delta": delta})
        contributions.sort(key=lambda item: abs(item["delta"]), reverse=True)
        top = contributions[0]
        reasons.append(
            f"Largest feature gap versus the scored-account median is {top['feature']} "
            f"({top['value']:.3f} versus {top['reference_median']:.3f}). This comparison is associative, not causal."
        )

    return {
        "account_id": account_id,
        "risk_score": float(score),
        "model_name": model_name,
        "threshold": float(threshold),
        "ring_id": ring_id,
        "related_accounts": sorted(related),
        "shared_devices": shared_devices,
        "beneficiaries": beneficiaries,
        "important_transactions": important_txns,
        "influential_connections": neighbors[:8],
        "suspicious_paths": suspicious_paths(transactions, ring_accounts or [account_id]),
        "ring_accounts": ring_accounts,
        "reason_summaries": reasons,
        "risk_category": "high" if score >= threshold else "medium",
        "feature_contributions": contributions[:6],
        "baseline_feature_importance": (baseline_importance or [])[:6],
        "rapid_transfers": rapid[:6],
        "recent_transaction_count": recent_count,
        "earlier_transaction_count": earlier_count,
        "explanation_note": (
            "Feature gaps and Random Forest importances describe association with the score. "
            "They are not a causal explanation. GraphSAGE explanations here use neighborhood context and feature gaps, not GNNExplainer."
        ),
        "model_output_note": "The risk score is the model output. Graph fields are supporting evidence collected after scoring.",
        "disclaimer": DISCLAIMER,
    }
