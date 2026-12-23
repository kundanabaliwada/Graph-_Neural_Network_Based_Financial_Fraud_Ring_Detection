"""CSV schema validation for uploaded transaction files."""

from __future__ import annotations

from io import BytesIO

import pandas as pd

REQUIRED_COLUMNS = [
    "transaction_id",
    "timestamp",
    "source_account",
    "destination_account",
    "amount",
]
OPTIONAL_COLUMNS = ["device_id", "beneficiary_id", "channel", "is_fraud"]


class DatasetValidationError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def _parse_fraud_label(value) -> int | None:
    if value is None or pd.isna(value) or str(value).strip().lower() in {"", "nan", "none", "null"}:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value) == 1.0:
            return 1
        if float(value) == 0.0:
            return 0
    text = str(value).strip().lower()
    if text in {"1", "1.0", "true", "yes", "fraud"}:
        return 1
    if text in {"0", "0.0", "false", "no", "legit", "legitimate"}:
        return 0
    raise ValueError(f"Unrecognized is_fraud value: {value}")


def load_and_validate_csv(raw: bytes, max_rows: int) -> tuple[pd.DataFrame, dict]:
    errors: list[str] = []
    warnings: list[str] = []
    defaults: list[str] = []

    try:
        frame = pd.read_csv(BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - surface parse failures to the caller
        raise DatasetValidationError([f"File could not be parsed as CSV: {exc}"]) from exc

    if frame.empty:
        raise DatasetValidationError(["CSV contains no data rows."])
    if len(frame) > max_rows:
        raise DatasetValidationError([f"CSV has {len(frame)} rows; the limit is {max_rows}."])

    frame.columns = [str(col).strip() for col in frame.columns]
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        errors.append("Missing required columns: " + ", ".join(missing))
        raise DatasetValidationError(errors)

    unknown = [col for col in frame.columns if col not in REQUIRED_COLUMNS + OPTIONAL_COLUMNS]
    if unknown:
        warnings.append("Ignored unused columns: " + ", ".join(unknown))

    frame = frame.copy()
    for col in REQUIRED_COLUMNS:
        if frame[col].isna().any():
            errors.append(f"Column {col} contains empty values.")

    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    if frame["amount"].isna().any():
        errors.append("Column amount must be numeric.")
    elif (frame["amount"] <= 0).any():
        errors.append("Column amount must be greater than zero.")

    parsed_ts = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    if parsed_ts.isna().any():
        errors.append("Column timestamp contains values that are not valid dates.")
    else:
        frame["timestamp"] = parsed_ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    for col in ("transaction_id", "source_account", "destination_account"):
        frame[col] = frame[col].astype(str).str.strip()
        if (frame[col] == "").any() or (frame[col].str.lower() == "nan").any():
            errors.append(f"Column {col} contains blank identifiers.")

    if frame["transaction_id"].duplicated().any():
        errors.append("transaction_id values must be unique.")

    if "device_id" not in frame.columns:
        frame["device_id"] = frame["source_account"].map(lambda acc: f"DEV-DEFAULT-{acc}")
        defaults.append("device_id was missing; generated DEV-DEFAULT-{source_account}.")
    else:
        frame["device_id"] = frame["device_id"].fillna("").astype(str).str.strip()
        missing_device = frame["device_id"].isin(["", "nan", "None"])
        if missing_device.any():
            frame.loc[missing_device, "device_id"] = frame.loc[missing_device, "source_account"].map(
                lambda acc: f"DEV-DEFAULT-{acc}"
            )
            defaults.append("Blank device_id values were filled with DEV-DEFAULT-{source_account}.")

    if "beneficiary_id" not in frame.columns:
        frame["beneficiary_id"] = frame["destination_account"].map(lambda acc: f"BEN-DEFAULT-{acc}")
        defaults.append("beneficiary_id was missing; generated BEN-DEFAULT-{destination_account}.")
    else:
        frame["beneficiary_id"] = frame["beneficiary_id"].fillna("").astype(str).str.strip()
        missing_ben = frame["beneficiary_id"].isin(["", "nan", "None"])
        if missing_ben.any():
            frame.loc[missing_ben, "beneficiary_id"] = frame.loc[missing_ben, "destination_account"].map(
                lambda acc: f"BEN-DEFAULT-{acc}"
            )
            defaults.append("Blank beneficiary_id values were filled with BEN-DEFAULT-{destination_account}.")

    if "channel" not in frame.columns:
        frame["channel"] = "unknown"
        defaults.append("channel was missing; defaulted to unknown.")
    else:
        frame["channel"] = frame["channel"].fillna("unknown").astype(str).str.strip().replace("", "unknown")

    label_status = "absent"
    if "is_fraud" in frame.columns:
        parsed = []
        bad = 0
        for value in frame["is_fraud"].tolist():
            try:
                parsed.append(_parse_fraud_label(value))
            except ValueError:
                bad += 1
                parsed.append(None)
        if bad:
            errors.append("is_fraud must be empty or one of 0/1/true/false.")
        frame["is_fraud"] = parsed
        present = sum(v is not None for v in parsed)
        if present == 0:
            label_status = "absent"
            warnings.append("is_fraud is present but empty on every row; labels were not treated as negatives.")
        elif present < len(parsed):
            label_status = "partial"
            warnings.append("Some rows have no is_fraud label. Missing labels are excluded from evaluation, not treated as 0.")
        else:
            label_status = "complete"
    else:
        warnings.append(
            "No is_fraud column. Train a model on labeled data, then score this file with that saved run. "
            "Precision and recall are not reported for unlabeled files."
        )

    if errors:
        raise DatasetValidationError(errors)

    report = {
        "row_count": int(len(frame)),
        "columns": list(frame.columns),
        "warnings": warnings,
        "defaults_applied": defaults,
        "label_status": label_status,
        "required_columns": REQUIRED_COLUMNS,
    }
    return frame, report
