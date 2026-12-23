from fastapi.testclient import TestClient

from app.main import app


def test_demo_detection_alert_decision_and_audit_workflow():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200

        bad = client.post("/api/datasets/upload", files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")})
        assert bad.status_code == 422
        assert bad.json()["detail"]["errors"]

        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Judge demo"})
        assert demo.status_code == 200
        dataset_id = demo.json()["id"]
        preview = client.get(f"/api/datasets/{dataset_id}/preview")
        assert preview.status_code == 200
        preview_body = preview.json()
        assert preview_body["row_count"] > 0
        assert "is_fraud" not in preview_body["columns"]
        assert preview_body["blocked"] > 0
        assert preview_body["allowed"] > 0
        assert {row["result"] for row in preview_body["rows"]} <= {
            "Fraud detected. BLOCK.",
            "ALLOWED. The transaction is clear.",
        }
        assert "Fraud detected. BLOCK." in {row["result"] for row in preview_body["rows"]}
        assert "ALLOWED. The transaction is clear." in {row["result"] for row in preview_body["rows"]}

        run = client.post(
            "/api/runs",
            json={"dataset_id": dataset_id, "model_name": "graphsage", "seed": 42},
        )
        assert run.status_code == 200, run.text
        body = run.json()
        assert body["status"] == "succeeded"
        run_id = body["id"]

        metrics = client.get(f"/api/runs/{run_id}/metrics")
        assert metrics.status_code == 200
        comparison = metrics.json()["comparison"]
        assert comparison["graphsage"]["test"]["support"] == comparison["baseline"]["test"]["support"]

        sweep = client.get(f"/api/runs/{run_id}/threshold-sweep", params={"split": "validation"})
        assert sweep.status_code == 200
        assert len(sweep.json()["graphsage"]) > 3

        graph = client.get(f"/api/runs/{run_id}/graph")
        assert graph.status_code == 200
        graph_body = graph.json()
        assert graph_body["nodes"]
        account_node = next(node for node in graph_body["nodes"] if node["type"] == "account")
        assert account_node["message"] in {
            "Fraud detected. BLOCK.",
            "HOLD. The transaction requires manual investigation.",
            "ALLOWED. The transaction is clear.",
        }

        decisions = client.get(f"/api/runs/{run_id}/decisions")
        assert decisions.status_code == 200
        decision_body = decisions.json()
        assert decision_body["blocked"] > 0
        assert decision_body["allowed"] > 0
        assert decision_body["held"] >= 0
        assert decision_body["items"][0]["message"] == "Fraud detected. BLOCK."
        assert decision_body["blocked_items"][0]["message"] == "Fraud detected. BLOCK."
        assert decision_body["allowed_items"][0]["message"] == "ALLOWED. The transaction is clear."
        assert "Fraud detected" in decision_body["summary"]
        assert "ALLOWED" in decision_body["summary"]
        assert "HOLD" in decision_body["summary"]

        alerts = client.get("/api/alerts")
        assert alerts.status_code == 200
        items = alerts.json()["items"]
        assert items, "demo detection should open at least one investigative alert"
        assert items[0]["message"] == "Fraud detected. BLOCK."
        alert_id = items[0]["id"]
        detail = client.get(f"/api/alerts/{alert_id}")
        evidence = detail.json()["evidence"]
        assert evidence["disclaimer"]
        assert 1 <= len(evidence["ring_accounts"]) <= 20
        assert all(step["source_account"] in evidence["ring_accounts"] for step in evidence["suspicious_paths"])

        decided = client.post(
            f"/api/alerts/{alert_id}/decision",
            json={"decision": "confirmed", "notes": "Reviewed shared device path", "actor": "judge"},
        )
        assert decided.status_code == 200
        assert decided.json()["status"] == "confirmed"

        audit = client.get("/api/audit")
        actions = {item["action"] for item in audit.json()["items"]}
        assert "alert_created" in actions
        assert "confirmed" in actions

        overview = client.get("/api/overview")
        overview_body = overview.json()
        assert overview_body["performance"] is not None
        assert overview_body["blocked_transactions"] > 0
        assert "ALLOWED" in overview_body["decision_summary"]
