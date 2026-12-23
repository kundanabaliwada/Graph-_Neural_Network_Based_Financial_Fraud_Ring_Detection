"""Account-level features. Fraud labels, ring ids, and scenario names are excluded."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "log_txn_count",
    "log_out_count",
    "log_in_count",
    "log_total_out",
    "log_total_in",
    "avg_amount",
    "max_amount",
    "unique_counterparties",
    "unique_devices",
    "unique_beneficiaries",
    "small_txn_ratio",
    "night_ratio",
    "active_days",
    "txns_per_active_day",
    "in_out_count_ratio",
    "amount_std",
    "observed_span_days",
    "txn_velocity_24h",
    "burst_day_ratio",
    "pass_through_ratio",
    "repeated_counterparty_ratio",
    "shared_beneficiary_peers",
    "device_reuse_peers",
    "recent_activity_ratio",
]


def _safe_log(value: float) -> float:
    return float(math.log1p(max(value, 0.0)))


def _max_window_count(timestamps: pd.Series, hours: int = 24) -> int:
    if timestamps.empty:
        return 0
    ordered = timestamps.sort_values().to_numpy()
    window = np.timedelta64(hours, "h")
    best = 1
    left = 0
    for right in range(len(ordered)):
        while ordered[right] - ordered[left] > window:
            left += 1
        best = max(best, right - left + 1)
    return int(best)


def build_account_features(transactions: pd.DataFrame, projection: nx.Graph) -> pd.DataFrame:
    del projection  # Graph structure is used by GraphSAGE edges, not copied into tabular features.
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp", "source_account", "destination_account"])
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce").fillna(0.0)
    frame["hour"] = frame["timestamp"].dt.hour
    frame["day"] = frame["timestamp"].dt.floor("D")
    if frame.empty:
        return pd.DataFrame(columns=FEATURE_NAMES)

    cutoff = frame["timestamp"].max()
    recent_start = cutoff - pd.Timedelta(days=3)

    beneficiary_users: dict[str, set[str]] = {}
    device_users: dict[str, set[str]] = {}
    for row in frame.itertuples(index=False):
        beneficiary_users.setdefault(str(row.beneficiary_id), set()).add(str(row.source_account))
        device_users.setdefault(str(row.device_id), set()).add(str(row.source_account))

    accounts = sorted(set(frame["source_account"]).union(set(frame["destination_account"])))
    rows = []
    for account in accounts:
        outbound = frame[frame["source_account"] == account]
        inbound = frame[frame["destination_account"] == account]
        both = pd.concat([outbound, inbound], ignore_index=True)
        amounts = both["amount"].astype(float)
        counterparties = set(outbound["destination_account"]).union(set(inbound["source_account"]))
        counterparties.discard(account)
        devices = set(outbound["device_id"].astype(str))
        beneficiaries = set(outbound["beneficiary_id"].astype(str))
        active_days = int(both["day"].nunique()) if len(both) else 0
        night = float(((both["hour"] < 6) | (both["hour"] >= 22)).mean()) if len(both) else 0.0
        small = float((amounts < 50).mean()) if len(amounts) else 0.0
        out_count = int(len(outbound))
        in_count = int(len(inbound))
        total_out = float(outbound["amount"].sum()) if out_count else 0.0
        total_in = float(inbound["amount"].sum()) if in_count else 0.0
        span_days = 0.0
        if len(both):
            span_days = float((both["timestamp"].max() - both["timestamp"].min()).total_seconds() / 86400)
        day_counts = both.groupby("day").size() if len(both) else pd.Series(dtype=int)
        burst = float(day_counts.max() / len(both)) if len(both) else 0.0
        pair_counts = pd.concat(
            [
                outbound["destination_account"].astype(str),
                inbound["source_account"].astype(str),
            ],
            ignore_index=True,
        )
        repeated = float((pair_counts.value_counts() > 1).sum() / max(len(counterparties), 1)) if len(pair_counts) else 0.0
        shared_ben = 0
        for beneficiary in beneficiaries:
            shared_ben = max(shared_ben, len(beneficiary_users.get(beneficiary, set()) - {account}))
        device_peers = 0
        for device in devices:
            device_peers = max(device_peers, len(device_users.get(device, set()) - {account}))
        recent = int((both["timestamp"] >= recent_start).sum()) if len(both) else 0
        earlier = max(len(both) - recent, 0)
        rows.append(
            {
                "account_id": account,
                "log_txn_count": _safe_log(len(both)),
                "log_out_count": _safe_log(out_count),
                "log_in_count": _safe_log(in_count),
                "log_total_out": _safe_log(total_out),
                "log_total_in": _safe_log(total_in),
                "avg_amount": float(amounts.mean()) if len(amounts) else 0.0,
                "max_amount": float(amounts.max()) if len(amounts) else 0.0,
                "unique_counterparties": float(len(counterparties)),
                "unique_devices": float(len(devices)),
                "unique_beneficiaries": float(len(beneficiaries)),
                "small_txn_ratio": small,
                "night_ratio": night,
                "active_days": float(active_days),
                "txns_per_active_day": float(len(both) / active_days) if active_days else 0.0,
                "in_out_count_ratio": float(in_count / out_count) if out_count else float(in_count),
                "amount_std": float(amounts.std(ddof=0)) if len(amounts) else 0.0,
                "observed_span_days": span_days,
                "txn_velocity_24h": float(_max_window_count(both["timestamp"])) if len(both) else 0.0,
                "burst_day_ratio": burst,
                "pass_through_ratio": float(min(total_in, total_out) / max(total_in, total_out, 1e-9)),
                "repeated_counterparty_ratio": repeated,
                "shared_beneficiary_peers": float(shared_ben),
                "device_reuse_peers": float(device_peers),
                "recent_activity_ratio": float(recent / max(earlier, 1)),
            }
        )
    features = pd.DataFrame(rows).set_index("account_id").sort_index()
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return features[FEATURE_NAMES]
