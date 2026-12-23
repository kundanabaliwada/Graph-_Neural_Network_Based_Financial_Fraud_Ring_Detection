"""Prototype transaction recommendations. These are not payment authorizations."""

from __future__ import annotations

BLOCK_MESSAGE = "Fraud detected. BLOCK."
HOLD_MESSAGE = "HOLD. The transaction requires manual investigation."
ALLOW_MESSAGE = "ALLOWED. The transaction is clear."
UNLABELED_MESSAGE = "No fraud label. This row is not treated as clear."

DEFAULT_HOLD_THRESHOLD = 0.40


def policy_thresholds(block_threshold: float, hold_threshold: float | None = None) -> tuple[float, float]:
    block = float(block_threshold)
    hold = DEFAULT_HOLD_THRESHOLD if hold_threshold is None else float(hold_threshold)
    if hold < 0 or block > 1 or hold > block:
        raise ValueError("Hold threshold must be between 0 and the block threshold.")
    return hold, block


def decision_from_score(score: float, threshold: float, hold_threshold: float | None = None) -> dict:
    hold, block = policy_thresholds(threshold, hold_threshold)
    value = float(score)
    if value >= block:
        decision, message, detected = "BLOCK", BLOCK_MESSAGE, True
        category = "high"
    elif value >= hold:
        decision, message, detected = "HOLD", HOLD_MESSAGE, False
        category = "medium"
    else:
        decision, message, detected = "ALLOWED", ALLOW_MESSAGE, False
        category = "low"
    return {
        "fraud_detected": detected,
        "decision": decision,
        "message": message,
        "risk_category": category,
        "hold_threshold": hold,
        "block_threshold": block,
        "recommendation_note": (
            "This is a prototype recommendation from account risk scores. "
            "It is not a payment authorization and does not stop a transfer."
        ),
    }


def decision_from_label(label) -> dict:
    if label is None or label == "":
        return {
            "fraud_detected": None,
            "decision": "UNLABELED",
            "message": UNLABELED_MESSAGE,
        }
    blocked = int(label) == 1
    return {
        "fraud_detected": blocked,
        "decision": "BLOCK" if blocked else "ALLOWED",
        "message": BLOCK_MESSAGE if blocked else ALLOW_MESSAGE,
    }


def transaction_decision(
    source_score: float,
    destination_score: float,
    threshold: float,
    hold_threshold: float | None = None,
) -> dict:
    score = max(float(source_score), float(destination_score))
    payload = decision_from_score(score, threshold, hold_threshold)
    payload["risk_score"] = score
    payload["score_basis"] = "maximum of the source and destination account scores"
    return payload
