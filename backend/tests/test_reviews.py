from sqlalchemy import create_engine, text

from fastapi.testclient import TestClient

from app.db import Base, migrate_schema
from app.main import app
from app.services.identity import transaction_content_hash
import pandas as pd


def _run_demo(client: TestClient, seed: int) -> tuple[str, str]:
    demo = client.post("/api/datasets/demo", json={"seed": seed, "name": f"Demo {seed}"})
    assert demo.status_code == 200
    dataset_id = demo.json()["id"]
    run = client.post("/api/runs", json={"dataset_id": dataset_id, "model_name": "graphsage", "seed": seed})
    assert run.status_code == 200, run.text
    return dataset_id, run.json()["id"]


def test_content_hash_ignores_row_order_and_changes_with_data():
    frame = pd.DataFrame(
        [
            {"transaction_id": "T2", "timestamp": "2026-01-01", "source_account": "A", "destination_account": "B", "amount": 10, "device_id": "D", "beneficiary_id": "N", "channel": "upi", "is_fraud": 0},
            {"transaction_id": "T1", "timestamp": "2026-01-02", "source_account": "B", "destination_account": "C", "amount": 12.5, "device_id": "D", "beneficiary_id": "N", "channel": "upi", "is_fraud": 1},
        ]
    )
    shuffled = frame.iloc[::-1].reset_index(drop=True)
    assert transaction_content_hash(frame) == transaction_content_hash(shuffled)
    changed = frame.copy()
    changed.loc[0, "amount"] = 11
    assert transaction_content_hash(frame) != transaction_content_hash(changed)


def test_dismissed_alert_survives_identical_rerun_and_not_different_data():
    with TestClient(app) as client:
        _, first_run = _run_demo(client, 42)
        alerts = client.get("/api/alerts", params={"run_id": first_run}).json()["items"]
        assert alerts
        alert = alerts[0]
        dismissed = client.post(
            f"/api/alerts/{alert['id']}/decision",
            json={"decision": "dismissed", "notes": "Checked shared device and cleared", "actor": "judge"},
        )
        assert dismissed.status_code == 200

        _, second_run = _run_demo(client, 42)
        rerun_alerts = client.get("/api/alerts", params={"run_id": second_run, "q": alert["account_id"]}).json()["items"]
        carried = next(item for item in rerun_alerts if item["account_id"] == alert["account_id"])
        assert carried["status"] == "dismissed"
        assert carried["notes"] == "Checked shared device and cleared"
        assert carried["previously_reviewed"] is True
        assert carried["previous_alert_id"] == alert["id"]
        assert carried["history_hint"] is None

        detail = client.get(f"/api/alerts/{carried['id']}").json()
        assert any(event["action"] == "decision_carried" for event in detail["audit"])

        _, other_run = _run_demo(client, 7)
        other_alerts = client.get("/api/alerts", params={"run_id": other_run, "page_size": 100}).json()["items"]
        copied = [item for item in other_alerts if item["status"] == "dismissed" and item["notes"] == "Checked shared device and cleared"]
        assert copied == []
        same_account = [item for item in other_alerts if item["account_id"] == alert["account_id"]]
        assert same_account, "seed 7 should still flag the dismissed demo account so the hint can be checked"
        fresh = same_account[0]
        assert fresh["status"] == "open"
        assert fresh["notes"] == ""
        assert fresh["previously_reviewed"] is False
        assert fresh["history_hint"]["alert_id"] in {alert["id"], carried["id"]}
        assert fresh["history_hint"]["status"] == "dismissed"


def test_migration_adds_review_columns_and_keeps_existing_rows(tmp_path):
    db_path = tmp_path / "legacy.db"
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE datasets (id VARCHAR(64) PRIMARY KEY, name VARCHAR(200))"))
        connection.execute(text("CREATE TABLE alerts (id VARCHAR(64) PRIMARY KEY, notes TEXT)"))
        connection.execute(text("INSERT INTO datasets (id, name) VALUES ('ds-old', 'Legacy')"))
        connection.execute(text("INSERT INTO alerts (id, notes) VALUES ('alt-old', 'kept')"))

    # migrate_schema uses the process engine; point a local engine at the legacy file and apply the same ALTERs.
    from app import db as db_module

    original = db_module.engine
    db_module.engine = engine
    try:
        migrate_schema()
    finally:
        db_module.engine = original
        engine.dispose()

    check = create_engine(f"sqlite:///{db_path}")
    with check.begin() as connection:
        dataset_columns = {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(datasets)").fetchall()}
        alert_columns = {row[1] for row in connection.exec_driver_sql("PRAGMA table_info(alerts)").fetchall()}
        note = connection.execute(text("SELECT notes FROM alerts WHERE id = 'alt-old'")).scalar_one()
        name = connection.execute(text("SELECT name FROM datasets WHERE id = 'ds-old'")).scalar_one()
    check.dispose()
    assert "content_hash" in dataset_columns
    assert "previous_alert_id" in alert_columns
    assert note == "kept"
    assert name == "Legacy"
    assert Base.metadata.tables["datasets"].c.content_hash is not None
