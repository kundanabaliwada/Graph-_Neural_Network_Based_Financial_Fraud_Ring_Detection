"""Ring-holdout evaluation. Thresholds are chosen on validation accounts only."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from app.ml.baseline import predict_baseline, train_baseline
from app.ml.features import FEATURE_NAMES, build_account_features
from app.ml.graph_build import build_account_projection, projection_edge_index
from app.ml.graphsage import predict_graphsage, train_graphsage
from app.ml.metrics import classification_metrics, select_threshold
from app.ml.splits import ring_holdout_split


def evaluate_ring_holdout(transactions, accounts, seed: int, epochs: int = 20) -> dict:
    projection = build_account_projection(transactions)
    features = build_account_features(transactions, projection)
    account_ids = features.index.tolist()
    label_map = dict(zip(accounts["account_id"], accounts["account_label"]))
    ring_map = {
        row.account_id: row.ring_id
        for row in accounts.itertuples(index=False)
        if isinstance(row.ring_id, str) and row.ring_id
    }
    labeled = [acc for acc in account_ids if acc in label_map]
    labels = [int(label_map[acc]) for acc in labeled]
    split = ring_holdout_split(labeled, labels, ring_map, seed)
    y = np.array([int(label_map.get(acc, 0)) for acc in account_ids])
    train_mask = np.array([acc in set(split["train"]) for acc in account_ids])
    val_mask = np.array([acc in set(split["validation"]) for acc in account_ids])
    test_mask = np.array([acc in set(split["test"]) for acc in account_ids])

    scaler = StandardScaler()
    scaler.fit(features.loc[split["train"], FEATURE_NAMES].to_numpy(dtype=float))
    scaled = scaler.transform(features[FEATURE_NAMES].to_numpy(dtype=float))
    edges = np.array(projection_edge_index(projection, account_ids), dtype=np.int64)
    sage, _ = train_graphsage(scaled, edges, y, train_mask, val_mask, seed=seed, epochs=epochs)
    baseline = train_baseline(scaled[train_mask], y[train_mask], seed=seed)
    sage_scores = predict_graphsage(sage, scaled, edges)
    base_scores = predict_baseline(baseline, scaled)
    sage_threshold = select_threshold(y[val_mask], sage_scores[val_mask])
    base_threshold = select_threshold(y[val_mask], base_scores[val_mask])
    return {
        "held_out_ring": split["held_out_ring"],
        "graphsage": classification_metrics(y[test_mask], sage_scores[test_mask], sage_threshold),
        "baseline": classification_metrics(y[test_mask], base_scores[test_mask], base_threshold),
        "graphsage_threshold": sage_threshold,
        "baseline_threshold": base_threshold,
    }
