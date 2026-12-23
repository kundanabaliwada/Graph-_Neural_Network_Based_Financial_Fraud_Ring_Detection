import numpy as np
import pandas as pd

from app.ml.baseline import predict_baseline, train_baseline
from app.ml.features import FEATURE_NAMES, build_account_features
from app.ml.graph_build import build_account_projection, build_heterogeneous_graph, projection_edge_index
from app.ml.graphsage import GraphSAGEClassifier, predict_graphsage, train_graphsage
from app.ml.metrics import classification_metrics, select_threshold
from app.ml.pipeline import derive_account_labels, run_detection
from app.ml.splits import stratified_account_split
from app.ml.synthetic import generate_synthetic_dataset
from app.ml.validation import DatasetValidationError, load_and_validate_csv


def test_synthetic_generation_is_deterministic_and_labeled():
    first = generate_synthetic_dataset(seed=7, n_retail=40, n_merchants=4, n_rings=2, ring_size=6)
    second = generate_synthetic_dataset(seed=7, n_retail=40, n_merchants=4, n_rings=2, ring_size=6)
    assert first.transactions.equals(second.transactions)
    assert first.meta["n_fraud_transactions"] > 0
    assert set(first.accounts["role"]) >= {"retail", "merchant_hard_negative", "fraud_ring"}
    assert int(first.accounts["is_hard_negative"].sum()) == 4
    assert "planted" in first.meta["label_rule"]


def test_csv_validation_rejects_bad_files_and_does_not_impute_labels():
    bad = b"transaction_id,amount\n1,2\n"
    try:
        load_and_validate_csv(bad, 100)
        assert False, "expected validation error"
    except DatasetValidationError as exc:
        assert any("Missing required columns" in err for err in exc.errors)

    csv = (
        "transaction_id,timestamp,source_account,destination_account,amount,is_fraud\n"
        "TX1,2026-01-01T10:00:00Z,A1,A2,12.5,\n"
        "TX2,2026-01-01T11:00:00Z,A2,A3,15.0,1\n"
    ).encode()
    frame, report = load_and_validate_csv(csv, 100)
    assert report["label_status"] == "partial"
    assert pd.isna(frame.loc[0, "is_fraud"])
    assert "device_id" in frame.columns
    labels = derive_account_labels(frame)
    # A1 is unlabeled on its only row, but A2/A3 are touched by the labeled fraud row.
    assert labels is not None
    assert set(labels["account_id"]) >= {"A2", "A3"}


def test_graph_contains_typed_nodes_and_edges():
    bundle = generate_synthetic_dataset(seed=3, n_retail=30, n_merchants=3, n_rings=1, ring_size=6)
    graph = build_heterogeneous_graph(bundle.transactions)
    types = {data["node_type"] for _, data in graph.nodes(data=True)}
    assert types == {"account", "device", "beneficiary", "transaction"}
    edge_types = {data["edge_type"] for _, _, data in graph.edges(data=True)}
    assert {"SENT", "RECEIVED", "USED_DEVICE", "LINKED_BENEFICIARY", "PARTICIPATED_IN"} <= edge_types
    projection = build_account_projection(bundle.transactions)
    assert projection.number_of_nodes() > 0
    features = build_account_features(bundle.transactions, projection)
    assert list(features.columns) == FEATURE_NAMES
    assert "account_label" not in features.columns
    assert "is_fraud" not in features.columns


def test_split_is_disjoint_and_metrics_handle_undefined_precision():
    ids = [f"A{i}" for i in range(30)]
    labels = [1] * 10 + [0] * 20
    split = stratified_account_split(ids, labels, seed=1)
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["validation"]).isdisjoint(split["test"])
    metrics = classification_metrics(np.array([0, 0, 1]), np.array([0.1, 0.2, 0.3]), 0.9)
    assert metrics["precision"] is None
    assert metrics["confusion_matrix"]["fn"] == 1
    threshold = select_threshold(np.array([0, 1, 0, 1]), np.array([0.1, 0.8, 0.2, 0.7]))
    assert 0.05 <= threshold <= 0.95


def test_graphsage_trains_and_scores_and_baseline_runs(tmp_path):
    bundle = generate_synthetic_dataset(seed=11, n_retail=36, n_merchants=4, n_rings=2, ring_size=6)
    projection = build_account_projection(bundle.transactions)
    features = build_account_features(bundle.transactions, projection)
    account_ids = features.index.tolist()
    labels = bundle.accounts.set_index("account_id").loc[account_ids, "account_label"].to_numpy()
    x = features.to_numpy(dtype=float)
    edges = np.array(projection_edge_index(projection, account_ids))
    train_mask = np.array([i % 5 != 0 for i in range(len(account_ids))])
    val_mask = ~train_mask
    model, meta = train_graphsage(x, edges, labels, train_mask, val_mask, seed=11, epochs=4, hidden=8)
    scores = predict_graphsage(model, x, edges)
    assert isinstance(model, GraphSAGEClassifier)
    assert scores.shape == (len(account_ids),)
    assert np.all((scores >= 0) & (scores <= 1))
    assert meta["epochs_ran"] >= 1

    baseline = train_baseline(x[train_mask], labels[train_mask], seed=11)
    base_scores = predict_baseline(baseline, x)
    assert base_scores.shape == scores.shape


def test_pipeline_uses_identical_splits_and_reports_hard_negatives(tmp_path):
    bundle = generate_synthetic_dataset(seed=5, n_retail=40, n_merchants=4, n_rings=2, ring_size=6)
    labels = bundle.accounts[["account_id", "account_label"]]
    hard = set(bundle.accounts.loc[bundle.accounts["is_hard_negative"] == 1, "account_id"])
    result = run_detection(
        transactions=bundle.transactions,
        labels=labels,
        hard_negatives=hard,
        model_name="graphsage",
        seed=5,
        artifact_dir=tmp_path / "run",
    )
    assert result["split"]["test"] > 0
    assert set(result["split_ids"]["train"]).isdisjoint(result["split_ids"]["test"])
    sage_test = result["comparison"]["graphsage"]["test"]
    base_test = result["comparison"]["baseline"]["test"]
    assert sage_test["support"] == base_test["support"]
    assert "pr_auc" in sage_test
    assert sage_test["hard_negatives"]["hard_negative_count"] >= 0
    assert result["evidence"] or result["flagged_accounts"] == []
    assert (tmp_path / "run" / "graphsage.pt").exists()
