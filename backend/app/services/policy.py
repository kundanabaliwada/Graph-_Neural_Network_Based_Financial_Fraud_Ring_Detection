"""Configurable review thresholds. These values recommend a review action. They do not authorize payments."""

from __future__ import annotations

import json

from app.config import settings


def _path():
    return settings.data_dir / "policy.json"


def current_hold_threshold() -> float:
    path = _path()
    if path.exists():
        try:
            value = float(json.loads(path.read_text()).get("hold_threshold"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return float(settings.hold_threshold)
        if 0 <= value <= 1:
            return value
    return float(settings.hold_threshold)


def save_hold_threshold(value: float) -> float:
    threshold = float(value)
    if threshold < 0 or threshold > 1:
        raise ValueError("Hold threshold must be between 0 and 1.")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    _path().write_text(json.dumps({"hold_threshold": threshold}))
    settings.hold_threshold = threshold
    return threshold


def policy_payload() -> dict:
    hold = current_hold_threshold()
    return {
        "hold_threshold": hold,
        "block_rule": "BLOCK when the account score is at or above the run's operating threshold.",
        "hold_rule": "HOLD when the score is at or above the hold threshold and below the operating threshold.",
        "allow_rule": "ALLOW when the score is below the hold threshold.",
        "note": "ALLOW, HOLD, and BLOCK are prototype recommendations from account scores. They do not authorize or stop a payment.",
    }
