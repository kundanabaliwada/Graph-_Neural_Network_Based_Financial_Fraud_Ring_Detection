from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd

from app.config import settings
from app.db import DatasetRecord, utcnow
from app.ml.synthetic import generate_synthetic_dataset, transactions_for_model
from app.ml.validation import DatasetValidationError, load_and_validate_csv
from app.services.identity import transaction_content_hash


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def dataset_dir(dataset_id: str) -> Path:
    if not dataset_id.replace("-", "").isalnum():
        raise ValueError("Invalid dataset id.")
    path = (settings.data_dir / "datasets" / dataset_id).resolve()
    root = (settings.data_dir / "datasets").resolve()
    if root not in path.parents and path != root:
        raise ValueError("Invalid dataset path.")
    return path


def save_dataset_files(dataset_id: str, transactions: pd.DataFrame, accounts: pd.DataFrame | None, meta: dict) -> Path:
    folder = dataset_dir(dataset_id)
    folder.mkdir(parents=True, exist_ok=True)
    transactions.to_csv(folder / "transactions.csv", index=False)
    if accounts is not None:
        accounts.to_csv(folder / "accounts.csv", index=False)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return folder


def create_demo_dataset(session, seed: int, name: str, preset: str = "standard") -> DatasetRecord:
    bundle = generate_synthetic_dataset(seed=seed, preset=preset)
    dataset_id = new_id("ds")
    transactions = bundle.transactions
    meta = {
        **bundle.meta,
        "name": name,
        "source": "demo",
        "label_status": "complete",
    }
    folder = save_dataset_files(dataset_id, transactions, bundle.accounts, meta)
    record = DatasetRecord(
        id=dataset_id,
        name=name,
        source="demo",
        row_count=int(len(transactions)),
        account_count=int(bundle.accounts.shape[0]),
        label_status="complete",
        storage_dir=str(folder),
        validation_json=json.dumps(
            {
                "row_count": int(len(transactions)),
                "warnings": [],
                "defaults_applied": [],
                "label_status": "complete",
                "ground_truth": bundle.meta,
            }
        ),
        content_hash=transaction_content_hash(transactions),
        created_at=utcnow(),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def create_uploaded_dataset(session, filename: str, raw: bytes) -> DatasetRecord:
    frame, report = load_and_validate_csv(raw, settings.max_upload_rows)
    dataset_id = new_id("ds")
    accounts = None
    account_count = len(set(frame["source_account"]).union(set(frame["destination_account"])))
    meta = {
        "name": filename,
        "source": "upload",
        "label_status": report["label_status"],
        "validation": report,
    }
    folder = save_dataset_files(dataset_id, frame, accounts, meta)
    record = DatasetRecord(
        id=dataset_id,
        name=filename[:180] or "uploaded.csv",
        source="upload",
        row_count=int(len(frame)),
        account_count=int(account_count),
        label_status=report["label_status"],
        storage_dir=str(folder),
        validation_json=json.dumps(report),
        content_hash=transaction_content_hash(frame),
        created_at=utcnow(),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def load_transactions(record: DatasetRecord) -> pd.DataFrame:
    path = Path(record.storage_dir) / "transactions.csv"
    frame = pd.read_csv(path)
    if "is_fraud" in frame.columns:
        frame["is_fraud"] = frame["is_fraud"].apply(lambda v: None if pd.isna(v) else int(v))
    return frame


def load_accounts(record: DatasetRecord) -> pd.DataFrame | None:
    path = Path(record.storage_dir) / "accounts.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def model_transactions(record: DatasetRecord) -> pd.DataFrame:
    frame = load_transactions(record)
    # Keep is_fraud only for label derivation after features are defined by callers.
    return frame


def _label_or_none(value):
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return None
    return int(value)


def backfill_content_hashes(session) -> int:
    updated = 0
    rows = session.query(DatasetRecord).filter((DatasetRecord.content_hash.is_(None)) | (DatasetRecord.content_hash == "")).all()
    for record in rows:
        path = Path(record.storage_dir) / "transactions.csv"
        if not path.exists():
            continue
        record.content_hash = transaction_content_hash(load_transactions(record))
        updated += 1
    if updated:
        session.commit()
    return updated


def public_preview(record: DatasetRecord, limit: int = 12) -> dict:
    from app.ml.decision import decision_from_label

    frame = load_transactions(record)
    preview_cols = [c for c in frame.columns if c not in {"scenario", "is_fraud"}]
    labeled = "is_fraud" in frame.columns
    prepared = []
    blocked = allowed = unlabeled = 0
    for record_row in frame.to_dict(orient="records"):
        row = {col: ("" if record_row.get(col) is None else record_row.get(col)) for col in preview_cols}
        if labeled:
            verdict = decision_from_label(_label_or_none(record_row.get("is_fraud")))
            row["decision"] = verdict["decision"]
            row["result"] = verdict["message"]
            if verdict["decision"] == "BLOCK":
                blocked += 1
            elif verdict["decision"] == "ALLOWED":
                allowed += 1
            else:
                unlabeled += 1
        prepared.append(row)

    if labeled:
        fraud_rows = [row for row in prepared if row["decision"] == "BLOCK"]
        clear_rows = [row for row in prepared if row["decision"] == "ALLOWED"]
        other_rows = [row for row in prepared if row["decision"] not in {"BLOCK", "ALLOWED"}]
        fraud_take = min(len(fraud_rows), max(1, limit // 2)) if fraud_rows else 0
        clear_take = min(len(clear_rows), limit - fraud_take)
        chosen = fraud_rows[:fraud_take] + clear_rows[:clear_take]
        if len(chosen) < limit:
            chosen.extend(other_rows[: limit - len(chosen)])
        if len(chosen) < limit:
            chosen.extend(fraud_rows[fraud_take : fraud_take + (limit - len(chosen))])
        columns = ["result"] + preview_cols
        summary = (
            f"Fraud detected on {blocked} transactions. BLOCK. "
            f"{allowed} transactions are ALLOWED. The transaction is clear."
        )
        if unlabeled:
            summary += f" {unlabeled} transactions have no fraud label."
    else:
        chosen = prepared[:limit]
        columns = preview_cols
        summary = "This file has no fraud labels. Train on labeled data, then score this file with a saved run. Precision and recall are not reported."

    return {
        "dataset_id": record.id,
        "columns": columns,
        "rows": chosen,
        "row_count": int(len(frame)),
        "blocked": blocked,
        "allowed": allowed,
        "unlabeled": unlabeled,
        "summary": summary,
    }


# Re-export for routes that catch validation failures.
__all__ = [
    "DatasetValidationError",
    "create_demo_dataset",
    "create_uploaded_dataset",
    "load_accounts",
    "load_transactions",
    "model_transactions",
    "public_preview",
    "transactions_for_model",
]
