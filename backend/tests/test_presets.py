from fastapi.testclient import TestClient

from app.main import app
from app.ml.ring_eval import evaluate_ring_holdout
from app.ml.splits import ring_holdout_split
from app.ml.synthetic import generate_synthetic_dataset


def test_presets_are_deterministic_and_standard_adds_lookalikes():
    easy_a = generate_synthetic_dataset(seed=4, preset="easy", n_retail=40, n_merchants=4, n_rings=2, ring_size=6)
    easy_b = generate_synthetic_dataset(seed=4, preset="easy", n_retail=40, n_merchants=4, n_rings=2, ring_size=6)
    assert easy_a.transactions.equals(easy_b.transactions)

    standard_a = generate_synthetic_dataset(seed=4, preset="standard", n_retail=80, n_merchants=6)
    standard_b = generate_synthetic_dataset(seed=4, preset="standard", n_retail=80, n_merchants=6)
    assert standard_a.transactions.equals(standard_b.transactions)
    assert set(standard_a.transactions["scenario"]) >= {"payroll", "rent_split", "group_collection", "family_share"}
    assert any(str(name).startswith("friend_circle") for name in standard_a.transactions["scenario"])
    assert standard_a.meta["n_fraud_transactions"] > 0
    assert 8 in standard_a.meta["ring_sizes"]
    assert not easy_a.transactions.equals(standard_a.transactions.iloc[: len(easy_a.transactions)])
    assert not (standard_a.transactions["source_account"] == standard_a.transactions["destination_account"]).any()


def test_ring_holdout_keeps_a_whole_ring_out_of_training():
    bundle = generate_synthetic_dataset(seed=5, preset="standard", n_retail=80, n_merchants=6)
    ids = bundle.accounts["account_id"].tolist()
    labels = bundle.accounts["account_label"].astype(int).tolist()
    rings = {
        row.account_id: row.ring_id
        for row in bundle.accounts.itertuples(index=False)
        if isinstance(row.ring_id, str) and row.ring_id
    }
    split = ring_holdout_split(ids, labels, rings, seed=5)
    held = split["held_out_ring"]
    held_accounts = {acc for acc, ring in rings.items() if ring == held}
    assert held_accounts
    assert held_accounts.isdisjoint(split["train"])
    assert held_accounts.isdisjoint(split["validation"])
    assert held_accounts.issubset(split["test"])

    report = evaluate_ring_holdout(bundle.transactions, bundle.accounts, seed=5, epochs=3)
    assert report["held_out_ring"]
    assert "pr_auc" in report["graphsage"]
    assert "pr_auc" in report["baseline"]


def test_ring_holdout_api_rejects_uploads_and_scores_demo_rings():
    with TestClient(app) as client:
        demo = client.post("/api/datasets/demo", json={"seed": 42, "name": "Ring demo", "preset": "standard"})
        assert demo.status_code == 200, demo.text
        report = client.post(f"/api/datasets/{demo.json()['id']}/ring-holdout", json={"seed": 42})
        assert report.status_code == 200, report.text
        body = report.json()
        assert body["held_out_ring"].startswith("RING-")
        assert "precision" in body["graphsage"]
        assert "precision" in body["baseline"]

        uploaded = client.post(
            "/api/datasets/upload",
            files={"file": ("plain.csv", b"transaction_id,timestamp,source_account,destination_account,amount\nT1,2026-02-01T10:00:00Z,A1,A2,12\n", "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        denied = client.post(f"/api/datasets/{uploaded.json()['id']}/ring-holdout", json={"seed": 42})
        assert denied.status_code == 422
        assert "ring" in denied.json()["detail"].lower()
