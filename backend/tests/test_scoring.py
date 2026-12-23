import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.db import RunRecord, SessionLocal
from app.main import app


UNLABELED_CSV = """transaction_id,timestamp,source_account,destination_account,amount,device_id,beneficiary_id,channel
TXS1,2026-02-01T10:00:00Z,S1,S2,40,DS1,BS2,upi
TXS2,2026-02-01T11:00:00Z,S2,S3,55,DS2,BS3,card
TXS3,2026-02-01T12:00:00Z,S3,S4,20,DS2,BS4,wallet
TXS4,2026-02-02T09:00:00Z,S4,S5,18,DS4,BS5,upi
TXS5,2026-02-02T10:00:00Z,S5,S6,22,DS5,BS6,card
TXS6,2026-02-02T11:00:00Z,S6,S1,15,DS6,BS1,upi
TXS7,2026-02-03T08:00:00Z,S1,S3,19,DS1,BS3,wallet
TXS8,2026-02-03T09:00:00Z,S2,S5,25,DS2,BS5,card
TXS9,2026-02-03T10:00:00Z,S3,S6,31,DS3,BS6,upi
TXS10,2026-02-03T11:00:00Z,S4,S1,27,DS4,BS1,card
TXS11,2026-02-04T09:00:00Z,S5,S2,16,DS5,BS2,wallet
TXS12,2026-02-04T10:00:00Z,S6,S4,21,DS6,BS4,upi
"""


def test_unlabeled_upload_can_be_scored_with_a_saved_run():
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/datasets/upload",
            files={"file": ("score-me.csv", UNLABELED_CSV.encode(), "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        warnings = uploaded.json()["validation"]["warnings"]
        assert any("saved run" in warning for warning in warnings)
        assert not any("Detection can score the file" in warning for warning in warnings)

        blocked = client.post("/api/runs", json={"dataset_id": uploaded.json()["id"], "model_name": "graphsage", "seed": 42})
        assert blocked.status_code == 422

        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Train demo"})
        trained = client.post("/api/runs", json={"dataset_id": demo.json()["id"], "model_name": "graphsage", "seed": 42})
        assert trained.status_code == 200, trained.text
        source_id = trained.json()["id"]
        assert trained.json()["metrics"]["comparison"]["graphsage"]["test"]["support"] > 0

        scored = client.post(
            "/api/runs",
            json={"dataset_id": uploaded.json()["id"], "source_run_id": source_id, "model_name": "graphsage", "seed": 42},
        )
        assert scored.status_code == 200, scored.text
        body = scored.json()
        assert body["status"] == "succeeded"
        assert body["metrics"]["scoring_only"] is True
        assert body["metrics"]["comparison"] is None

        metrics = client.get(f"/api/runs/{body['id']}/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["comparison"] is None
        assert "not reported" in metrics.json()["note"]

        sweep = client.get(f"/api/runs/{body['id']}/threshold-sweep")
        assert sweep.status_code == 200
        assert sweep.json()["graphsage"] == []

        graph = client.get(f"/api/runs/{body['id']}/graph")
        assert graph.status_code == 200
        assert graph.json()["nodes"]

        overview = client.get("/api/overview")
        assert overview.status_code == 200
        assert overview.json()["performance"] is None
        assert "not reported" in overview.json()["disclaimer"]

        alerts = client.get("/api/alerts", params={"run_id": body["id"]})
        assert alerts.status_code == 200


def test_scoring_rejects_feature_or_version_mismatch():
    with TestClient(app) as client:
        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Train demo"})
        trained = client.post("/api/runs", json={"dataset_id": demo.json()["id"], "model_name": "graphsage", "seed": 42})
        assert trained.status_code == 200, trained.text
        source_id = trained.json()["id"]

        session = SessionLocal()
        try:
            record = session.get(RunRecord, source_id)
            result_path = Path(record.artifact_dir) / "result.json"
            payload = json.loads(result_path.read_text())
            payload["feature_names"] = ["not_a_real_feature"]
            result_path.write_text(json.dumps(payload))
        finally:
            session.close()

        uploaded = client.post(
            "/api/datasets/upload",
            files={"file": ("score-me.csv", UNLABELED_CSV.encode(), "text/csv")},
        )
        mismatched = client.post(
            "/api/runs",
            json={"dataset_id": uploaded.json()["id"], "source_run_id": source_id, "seed": 42},
        )
        assert mismatched.status_code == 422
        assert "feature names" in mismatched.json()["detail"]
