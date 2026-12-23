from fastapi.testclient import TestClient

from app.config import settings
from app.main import app


def test_ring_of_eight_can_be_reviewed_with_an_override():
    settings.graphsage_epochs = 60
    with TestClient(app) as client:
        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Case demo"})
        run = client.post("/api/runs", json={"dataset_id": demo.json()["id"], "model_name": "graphsage", "seed": 42})
        assert run.status_code == 200, run.text
        run_id = run.json()["id"]

        listed = client.get(f"/api/runs/{run_id}/cases")
        assert listed.status_code == 200
        ring = next(item for item in listed.json()["items"] if item["size"] == 8)
        case = client.get(f"/api/runs/{run_id}/cases/{ring['ring_id']}")
        assert case.status_code == 200
        body = case.json()
        assert len(body["members"]) == 8
        assert body["timeline"]
        assert "inference" in body["cashout_note"]
        assert body["money_moved"] >= 0

        override_account = body["members"][0]["account_id"]
        decided = client.post(
            f"/api/runs/{run_id}/cases/{ring['ring_id']}/decision",
            json={
                "decision": "dismissed",
                "notes": "Ring reviewed together",
                "overrides": {override_account: "confirmed"},
                "actor": "judge",
            },
        )
        assert decided.status_code == 200, decided.text
        statuses = {member["account_id"]: member["status"] for member in decided.json()["members"]}
        assert statuses[override_account] == "confirmed"
        assert all(status == "dismissed" for account, status in statuses.items() if account != override_account)

        audit = client.get("/api/audit", params={"page_size": 100}).json()["items"]
        case_events = [item for item in audit if item["alert_id"] and item["notes"] == "Ring reviewed together"]
        assert len(case_events) == 8

        alerts = client.get("/api/alerts", params={"run_id": run_id, "page_size": 100}).json()["items"]
        assert any(item["ring_id"] in {None, ""} or item["account_id"] for item in alerts)
