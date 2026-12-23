"""Stable identity for transaction data, independent of dataset ids."""

from __future__ import annotations

import hashlib

import pandas as pd

HASH_COLUMNS = [
    "transaction_id",
    "timestamp",
    "source_account",
    "destination_account",
    "amount",
    "device_id",
    "beneficiary_id",
    "channel",
    "is_fraud",
]


def transaction_content_hash(frame: pd.DataFrame) -> str:
    """Hash normalized transaction rows so the same payments match across dataset ids."""
    ordered = pd.DataFrame()
    for column in HASH_COLUMNS:
        if column not in frame.columns:
            ordered[column] = ""
        else:
            ordered[column] = frame[column]
    ordered["transaction_id"] = ordered["transaction_id"].astype(str)
    ordered["timestamp"] = ordered["timestamp"].astype(str)
    ordered["source_account"] = ordered["source_account"].astype(str)
    ordered["destination_account"] = ordered["destination_account"].astype(str)
    ordered["device_id"] = ordered["device_id"].fillna("").astype(str)
    ordered["beneficiary_id"] = ordered["beneficiary_id"].fillna("").astype(str)
    ordered["channel"] = ordered["channel"].fillna("").astype(str)
    ordered["amount"] = ordered["amount"].map(lambda value: f"{float(value):.2f}")
    ordered["is_fraud"] = ordered["is_fraud"].map(_label_token)
    ordered = ordered.sort_values(["transaction_id", "timestamp", "source_account", "destination_account"]).reset_index(drop=True)
    payload = ordered.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _label_token(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return ""
    return str(int(value))
