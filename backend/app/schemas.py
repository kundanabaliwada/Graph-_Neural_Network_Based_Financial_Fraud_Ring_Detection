from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DemoRequest(BaseModel):
    seed: int = 42
    name: str = "NeuroTrace demo scenario"
    preset: str = "standard"


class RingHoldoutRequest(BaseModel):
    seed: int = 42


class DetectionRequest(BaseModel):
    dataset_id: str
    model_name: Literal["graphsage", "baseline"] = "graphsage"
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int = 42
    source_run_id: str | None = None


class DecisionRequest(BaseModel):
    decision: Literal["confirmed", "dismissed"]
    notes: str = ""
    actor: str = "investigator"


class CaseDecisionRequest(BaseModel):
    decision: Literal["confirmed", "dismissed"]
    notes: str = ""
    overrides: dict[str, Literal["confirmed", "dismissed"]] = {}
    actor: str = "investigator"


class NoteRequest(BaseModel):
    notes: str
    actor: str = "investigator"


class ErrorResponse(BaseModel):
    detail: str
    errors: list[str] = []


class HealthResponse(BaseModel):
    status: str
    service: str
    time_utc: datetime


class DatasetSummary(BaseModel):
    id: str
    name: str
    source: str
    row_count: int
    account_count: int
    label_status: str
    created_at: datetime
    validation: dict[str, Any]
