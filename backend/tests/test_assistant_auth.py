from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services.auth import seed_users


def test_assistant_uses_live_run_facts_and_features_exclude_labels():
    from app.ml.features import FEATURE_NAMES

    assert "is_fraud" not in FEATURE_NAMES
    assert "ring_id" not in FEATURE_NAMES
    assert "txn_velocity_24h" in FEATURE_NAMES
    with TestClient(app) as client:
        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Assistant demo"})
        run = client.post("/api/runs", json={"dataset_id": demo.json()["id"], "model_name": "graphsage", "seed": 42})
        assert run.status_code == 200, run.text
        metrics = client.get(f"/api/runs/{run.json()['id']}/metrics").json()
        assert metrics["comparison"]["graphsage"]["test"]["roc_auc"] is not None
        chat = client.post("/api/assistant/chat", json={"message": "Summarize the latest detection run."})
        assert chat.status_code == 200, chat.text
        body = chat.json()
        assert run.json()["id"] in body["answer"]
        assert body["source"] == "retrieved"
        history = client.get("/api/assistant/history")
        assert history.json()["items"]
        cleared = client.delete("/api/assistant/history")
        assert cleared.status_code == 200
        monitor = client.get(f"/api/runs/{run.json()['id']}/transactions?page_size=5")
        assert monitor.status_code == 200
        assert monitor.json()["items"]
        assert {item["decision"] for item in monitor.json()["items"]} <= {"ALLOW", "ALLOWED", "HOLD", "BLOCK"}


def test_auth_rejects_anonymous_writes_when_enabled():
    settings.auth_required = True
    settings.admin_password = "admin-pass"
    settings.investigator_password = "invest-pass"
    settings.viewer_password = "view-pass"
    seed_users()
    try:
        with TestClient(app) as client:
            denied = client.post("/api/datasets/demo", json={"seed": 1, "name": "No auth"})
            assert denied.status_code == 401
            login = client.post("/api/auth/login", json={"username": "viewer", "password": "view-pass"})
            assert login.status_code == 200
            token = login.json()["token"]
            viewer_write = client.post(
                "/api/datasets/demo",
                json={"seed": 1, "name": "Viewer write"},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert viewer_write.status_code == 403
            bad = client.post("/api/auth/login", json={"username": "viewer", "password": "wrong"})
            assert bad.status_code == 401
    finally:
        settings.auth_required = False
