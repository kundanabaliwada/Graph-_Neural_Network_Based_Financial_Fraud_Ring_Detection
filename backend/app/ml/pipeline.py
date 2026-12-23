"""End-to-end training, scoring, and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from app.config import settings
from app.services.policy import current_hold_threshold
from app.ml.baseline import load_baseline, predict_baseline, save_baseline, train_baseline
from app.ml.decision import decision_from_score, transaction_decision
from app.ml.explain import build_evidence, connected_rings
from app.ml.rings import describe_rings
from app.ml.features import FEATURE_NAMES, build_account_features
from app.ml.graph_build import build_account_projection, build_heterogeneous_graph, projection_edge_index
from app.ml.graphsage import load_graphsage, predict_graphsage, save_graphsage, train_graphsage
from app.ml.metrics import (
    classification_metrics,
    hard_negative_report,
    precision_at_k,
    select_threshold,
    threshold_sweep,
)
from app.ml.splits import stratified_account_split


GRAPH_ASSUMPTIONS = {
    "learning_setting": "transductive",
    "visibility": (
        "Training uses labels only from the training accounts. Validation and test labels "
        "are withheld from fitting and from threshold selection. Because the demo graph is "
        "a single snapshot, message passing can see edges and unlabeled features of "
        "validation and test accounts. That structural visibility is disclosed and is not "
        "the same as label leakage."
    ),
    "temporal_cutoff": (
        "The synthetic demo is generated as one observation window. The graph includes "
        "transactions at or before the dataset's latest timestamp. Future edges after that "
        "cutoff are not present. A production deployment should rebuild snapshots at the "
        "prediction time and exclude later transactions."
    ),
    "projection": (
        "The heterogeneous evidence graph keeps account, device, beneficiary, and "
        "transaction nodes. GraphSAGE runs on an account projection whose edges mean a "
        "transfer or a shared device. Labels are not copied onto nodes or edges."
    ),
    "feature_leakage_controls": (
        "Features use counts, amounts, timing, velocity, pass-through, shared beneficiaries, "
        "and device reuse. They do not include is_fraud, account labels, ring ids, scenario "
        "names, neighbor labels, or neighborhood size. The scaler is fit on training accounts only. "
        "GraphSAGE uses class-weighted loss and the Random Forest uses balanced class weights."
    ),
}


def derive_account_labels(transactions: pd.DataFrame) -> pd.DataFrame | None:
    if "is_fraud" not in transactions.columns:
        return None
    labeled = transactions[transactions["is_fraud"].notna()].copy()
    if labeled.empty:
        return None
    accounts = sorted(set(transactions["source_account"]).union(set(transactions["destination_account"])))
    fraud_accounts = set(labeled.loc[labeled["is_fraud"] == 1, "source_account"]).union(
        set(labeled.loc[labeled["is_fraud"] == 1, "destination_account"])
    )
    # Accounts touched only by unlabeled rows and never by a labeled row stay unlabeled.
    touched_labeled = set(labeled["source_account"]).union(set(labeled["destination_account"]))
    rows = []
    for account in accounts:
        if account not in touched_labeled and account not in fraud_accounts:
            continue
        rows.append({"account_id": account, "account_label": 1 if account in fraud_accounts else 0})
    if not rows:
        return None
    return pd.DataFrame(rows)


def infer_hard_negatives(transactions: pd.DataFrame, labels: pd.DataFrame, provided: set[str] | None) -> set[str]:
    if provided:
        return set(provided)
    counts = pd.concat(
        [transactions["source_account"], transactions["destination_account"]]
    ).value_counts()
    if counts.empty:
        return set()
    cutoff = float(counts.quantile(0.9))
    negatives = set(labels.loc[labels["account_label"] == 0, "account_id"])
    return {acc for acc in negatives if float(counts.get(acc, 0)) >= cutoff}


def _mask(account_ids: list[str], members: list[str]) -> np.ndarray:
    member_set = set(members)
    return np.array([acc in member_set for acc in account_ids], dtype=bool)


def _evaluate_split(labels: np.ndarray, scores: np.ndarray, mask: np.ndarray, threshold: float, account_ids: list[str], hard_negatives: set[str]) -> dict:
    y = labels[mask]
    s = scores[mask]
    ids = [acc for acc, keep in zip(account_ids, mask) if keep]
    metrics = classification_metrics(y, s, threshold)
    k = max(int(y.sum()), 1)
    metrics["precision_at_k"] = precision_at_k(y, s, k)
    metrics["precision_at_10"] = precision_at_k(y, s, 10)
    predicted = {acc for acc, score in zip(ids, s) if score >= threshold}
    metrics["hard_negatives"] = hard_negative_report(ids, predicted, hard_negatives)
    metrics["threshold_sweep"] = threshold_sweep(y, s)
    return metrics


def run_detection(
    transactions: pd.DataFrame,
    labels: pd.DataFrame | None,
    hard_negatives: set[str] | None,
    model_name: str,
    seed: int,
    artifact_dir: Path,
    requested_threshold: float | None = None,
) -> dict:
    if labels is None or labels.empty:
        raise ValueError(
            "Supervised detection needs account labels. Load the demo dataset, or upload a CSV "
            "with is_fraud values. Missing labels are not treated as negatives."
        )

    projection = build_account_projection(transactions)
    hetero = build_heterogeneous_graph(transactions)
    features = build_account_features(transactions, projection)
    label_map = dict(zip(labels["account_id"], labels["account_label"]))
    labeled_ids = [acc for acc in features.index.tolist() if acc in label_map]
    if len(labeled_ids) < 10:
        raise ValueError("Not enough labeled accounts to train and hold out a test split.")

    account_ids = features.index.tolist()
    y_all = np.array([int(label_map.get(acc, 0)) for acc in account_ids])
    # Unlabeled accounts, if any, are scored later but excluded from split and metrics.
    split = stratified_account_split(labeled_ids, [int(label_map[acc]) for acc in labeled_ids], seed)
    train_mask = _mask(account_ids, split["train"])
    val_mask = _mask(account_ids, split["validation"])
    test_mask = _mask(account_ids, split["test"])

    scaler = StandardScaler()
    scaler.fit(features.loc[split["train"], FEATURE_NAMES].to_numpy(dtype=float))
    scaled = scaler.transform(features[FEATURE_NAMES].to_numpy(dtype=float))
    edge_index = np.array(projection_edge_index(projection, account_ids), dtype=np.int64)

    sage, sage_meta = train_graphsage(
        scaled,
        edge_index,
        y_all,
        train_mask,
        val_mask,
        seed=seed,
        epochs=settings.graphsage_epochs,
        hidden=settings.graphsage_hidden,
    )
    baseline = train_baseline(scaled[train_mask], y_all[train_mask], seed=seed, kind="random_forest")

    sage_scores = predict_graphsage(sage, scaled, edge_index)
    base_scores = predict_baseline(baseline, scaled)

    hard_negative_ids = infer_hard_negatives(transactions, labels, hard_negatives)

    sage_threshold = select_threshold(y_all[val_mask], sage_scores[val_mask])
    base_threshold = select_threshold(y_all[val_mask], base_scores[val_mask])
    active_scores = sage_scores if model_name == "graphsage" else base_scores
    selected = sage_threshold if model_name == "graphsage" else base_threshold
    threshold = float(requested_threshold) if requested_threshold is not None else selected

    artifact_dir.mkdir(parents=True, exist_ok=True)
    save_graphsage(sage, artifact_dir / "graphsage.pt", scaled.shape[1], settings.graphsage_hidden)
    save_baseline(baseline, artifact_dir / "baseline.joblib")
    joblib.dump(scaler, artifact_dir / "scaler.joblib")

    score_rows = []
    for idx, account in enumerate(account_ids):
        split_name = "unlabeled"
        if account in split["train"]:
            split_name = "train"
        elif account in split["validation"]:
            split_name = "validation"
        elif account in split["test"]:
            split_name = "test"
        score_rows.append(
            {
                "account_id": account,
                "graphsage_score": float(sage_scores[idx]),
                "baseline_score": float(base_scores[idx]),
                "label": int(label_map[account]) if account in label_map else None,
                "split": split_name,
                "is_hard_negative": account in hard_negative_ids,
            }
        )

    flagged = {row["account_id"] for row in score_rows if (row["graphsage_score"] if model_name == "graphsage" else row["baseline_score"]) >= threshold}
    score_lookup = {
        row["account_id"]: (row["graphsage_score"] if model_name == "graphsage" else row["baseline_score"])
        for row in score_rows
    }
    rings = connected_rings(projection, flagged)
    ring_reports = describe_rings(projection, flagged, transactions)
    feature_importance = []
    if hasattr(baseline, "feature_importances_"):
        feature_importance = [
            {"feature": name, "importance": float(value)}
            for name, value in sorted(
                zip(FEATURE_NAMES, baseline.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        ]

    evidence = []
    for account in sorted(flagged):
        evidence.append(
            build_evidence(
                account_id=account,
                score=score_lookup[account],
                model_name=model_name,
                threshold=threshold,
                ring_id=rings.get(account),
                transactions=transactions,
                projection=projection,
                scores=score_lookup,
                feature_row=features.loc[account].to_dict() if account in features.index else None,
                feature_reference=features.median(numeric_only=True).to_dict(),
                baseline_importance=feature_importance,
            )
        )

    comparison = {
        "graphsage": {
            "validation_threshold": sage_threshold,
            "validation": _evaluate_split(y_all, sage_scores, val_mask, sage_threshold, account_ids, hard_negative_ids),
            "test": _evaluate_split(y_all, sage_scores, test_mask, sage_threshold, account_ids, hard_negative_ids),
            "test_at_operating_threshold": _evaluate_split(y_all, sage_scores, test_mask, threshold if model_name == "graphsage" else sage_threshold, account_ids, hard_negative_ids),
        },
        "baseline": {
            "model": "random_forest",
            "validation_threshold": base_threshold,
            "validation": _evaluate_split(y_all, base_scores, val_mask, base_threshold, account_ids, hard_negative_ids),
            "test": _evaluate_split(y_all, base_scores, test_mask, base_threshold, account_ids, hard_negative_ids),
            "test_at_operating_threshold": _evaluate_split(y_all, base_scores, test_mask, threshold if model_name != "graphsage" else base_threshold, account_ids, hard_negative_ids),
        },
    }

    result = {
        "model_name": model_name,
        "model_version": expected_model_version(model_name),
        "seed": seed,
        "threshold": threshold,
        "validation_selected_threshold": selected,
        "feature_names": FEATURE_NAMES,
        "split": {key: len(value) for key, value in split.items()},
        "split_ids": split,
        "graphsage_training": sage_meta,
        "comparison": comparison,
        "scores": score_rows,
        "rings": ring_reports,
        "flagged_accounts": sorted(flagged),
        "evidence": evidence,
        "baseline_feature_importance": feature_importance,
        "class_balance": {
            "train_positive": int(y_all[train_mask].sum()),
            "train_negative": int(train_mask.sum() - y_all[train_mask].sum()),
            "method": "GraphSAGE positive-class weighting and balanced Random Forest weights.",
        },
        "decision_policy": {
            "hold_threshold": current_hold_threshold(),
            "block_threshold": threshold,
            "note": "ALLOW, HOLD, and BLOCK are prototype recommendations derived from account scores.",
        },
        "graph_stats": {
            "heterogeneous_nodes": hetero.number_of_nodes(),
            "heterogeneous_edges": hetero.number_of_edges(),
            "account_projection_nodes": projection.number_of_nodes(),
            "account_projection_edges": projection.number_of_edges(),
            "node_types": ["account", "device", "beneficiary", "transaction"],
            "edge_types": ["SENT", "RECEIVED", "USED_DEVICE", "LINKED_BENEFICIARY", "PARTICIPATED_IN"],
        },
        "assumptions": GRAPH_ASSUMPTIONS,
        "hard_negative_ids": sorted(hard_negative_ids),
    }
    (artifact_dir / "result.json").write_text(json.dumps(result, default=str))
    return result


def expected_model_version(model_name: str) -> str:
    return settings.model_version if model_name == "graphsage" else settings.baseline_version


def score_with_saved_model(
    transactions: pd.DataFrame,
    labels: pd.DataFrame | None,
    hard_negatives: set[str] | None,
    model_name: str,
    source_dir: Path,
    artifact_dir: Path,
    threshold: float,
) -> dict:
    """Score accounts with a previously trained model. Does not train or report metrics."""
    source_result_path = source_dir / "result.json"
    if not source_result_path.exists():
        raise ValueError("Saved run artifacts are missing.")
    source_result = json.loads(source_result_path.read_text())
    saved_features = source_result.get("feature_names")
    if saved_features != FEATURE_NAMES:
        raise ValueError(
            "Saved model feature names do not match the current feature set. "
            f"Saved: {saved_features}. Current: {FEATURE_NAMES}."
        )
    saved_version = source_result.get("model_version")
    current_version = expected_model_version(model_name)
    if saved_version != current_version:
        raise ValueError(
            f"Saved model version {saved_version} does not match the current {model_name} version {current_version}."
        )
    if source_result.get("model_name") != model_name:
        raise ValueError(
            f"Saved run trained {source_result.get('model_name')}, so it cannot score a {model_name} request."
        )

    scaler_path = source_dir / "scaler.joblib"
    model_path = source_dir / ("graphsage.pt" if model_name == "graphsage" else "baseline.joblib")
    if not scaler_path.exists() or not model_path.exists():
        raise ValueError("Saved model or scaler is missing from the selected run.")

    projection = build_account_projection(transactions)
    hetero = build_heterogeneous_graph(transactions)
    features = build_account_features(transactions, projection)
    scaler = joblib.load(scaler_path)
    if getattr(scaler, "n_features_in_", None) != len(FEATURE_NAMES):
        raise ValueError("Saved scaler feature count does not match the current feature set.")
    scaled = scaler.transform(features[FEATURE_NAMES].to_numpy(dtype=float))
    account_ids = features.index.tolist()
    edge_index = np.array(projection_edge_index(projection, account_ids), dtype=np.int64)

    if model_name == "graphsage":
        model = load_graphsage(model_path)
        if model.conv1.in_channels != len(FEATURE_NAMES):
            raise ValueError("Saved GraphSAGE input size does not match the current feature set.")
        active_scores = predict_graphsage(model, scaled, edge_index)
        sage_scores = active_scores
        base_scores = [None] * len(account_ids)
    else:
        model = load_baseline(model_path)
        active_scores = predict_baseline(model, scaled)
        base_scores = active_scores
        sage_scores = [None] * len(account_ids)

    label_map = {}
    if labels is not None and not labels.empty:
        label_map = dict(zip(labels["account_id"], labels["account_label"]))
    hard_negative_ids = set(hard_negatives or [])

    score_rows = []
    for idx, account in enumerate(account_ids):
        score_rows.append(
            {
                "account_id": account,
                "graphsage_score": None if sage_scores[idx] is None else float(sage_scores[idx]),
                "baseline_score": None if base_scores[idx] is None else float(base_scores[idx]),
                "label": int(label_map[account]) if account in label_map else None,
                "split": "scored",
                "is_hard_negative": account in hard_negative_ids,
            }
        )

    score_key = "graphsage_score" if model_name == "graphsage" else "baseline_score"
    flagged = {row["account_id"] for row in score_rows if row[score_key] is not None and row[score_key] >= threshold}
    score_lookup = {row["account_id"]: row[score_key] for row in score_rows}
    rings = connected_rings(projection, flagged)
    ring_reports = describe_rings(projection, flagged, transactions)
    evidence = []
    for account in sorted(flagged):
        evidence.append(
            build_evidence(
                account_id=account,
                score=score_lookup[account],
                model_name=model_name,
                threshold=threshold,
                ring_id=rings.get(account),
                transactions=transactions,
                projection=projection,
                scores=score_lookup,
                feature_row=features.loc[account].to_dict() if account in features.index else None,
                feature_reference=features.median(numeric_only=True).to_dict(),
            )
        )

    result = {
        "model_name": model_name,
        "model_version": current_version,
        "threshold": threshold,
        "feature_names": FEATURE_NAMES,
        "scoring_only": True,
        "comparison": None,
        "split": None,
        "scores": score_rows,
        "rings": ring_reports,
        "flagged_accounts": sorted(flagged),
        "evidence": evidence,
        "graph_stats": {
            "heterogeneous_nodes": hetero.number_of_nodes(),
            "heterogeneous_edges": hetero.number_of_edges(),
            "account_projection_nodes": projection.number_of_nodes(),
            "account_projection_edges": projection.number_of_edges(),
            "node_types": ["account", "device", "beneficiary", "transaction"],
            "edge_types": ["SENT", "RECEIVED", "USED_DEVICE", "LINKED_BENEFICIARY", "PARTICIPATED_IN"],
        },
        "assumptions": GRAPH_ASSUMPTIONS,
        "note": "This run applied a saved model, scaler, and threshold. Precision and recall are not reported.",
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "result.json").write_text(json.dumps(result, default=str))
    return result


def graph_payload(
    transactions: pd.DataFrame,
    scores: list[dict],
    model_name: str,
    threshold: float,
    ring_id: str | None = None,
    min_amount: float | None = None,
    node_types: list[str] | None = None,
    focus_accounts: list[str] | None = None,
    stored_rings: list[dict] | None = None,
    start: str | None = None,
    end: str | None = None,
    min_risk: float | None = None,
) -> dict:
    score_key = "graphsage_score" if model_name == "graphsage" else "baseline_score"
    score_map = {row["account_id"]: row for row in scores}
    flagged = {
        row["account_id"]
        for row in scores
        if row[score_key] is not None and float(row[score_key]) >= threshold
    }
    projection = build_account_projection(transactions)
    if stored_rings:
        rings = {
            account: ring["ring_id"]
            for ring in stored_rings
            for account in ring["accounts"]
        }
    else:
        rings = connected_rings(projection, flagged)

    visible_accounts = set(focus_accounts or [])
    if ring_id:
        visible_accounts.update(acc for acc, rid in rings.items() if rid == ring_id)
    if not visible_accounts:
        # Default to the flagged accounts themselves so unrelated retail neighbors do not flood the canvas.
        visible_accounts = set(flagged)
    if not visible_accounts:
        visible_accounts = set(list(projection.nodes())[:40])

    tx = transactions.copy()
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], utc=True, errors="coerce")
    if min_amount is not None:
        tx = tx[tx["amount"] >= min_amount]
    if start:
        tx = tx[tx["timestamp"] >= pd.to_datetime(start, utc=True)]
    if end:
        tx = tx[tx["timestamp"] <= pd.to_datetime(end, utc=True)]
    if min_risk is not None:
        visible_accounts = {
            account
            for account in visible_accounts
            if float(score_map.get(account, {}).get(score_key) or 0.0) >= min_risk
        } or visible_accounts
    tx = tx[tx["source_account"].isin(visible_accounts) | tx["destination_account"].isin(visible_accounts)]

    allowed = set(node_types or ["account", "device", "beneficiary", "transaction"])
    nodes = {}
    edges = []

    def add_node(node_id: str, node_type: str, label: str, **extra):
        if node_type not in allowed:
            return
        nodes[node_id] = {"id": node_id, "type": node_type, "label": label, **extra}

    endpoint_accounts = set(visible_accounts)
    for row in tx.itertuples(index=False):
        endpoint_accounts.add(row.source_account)
        endpoint_accounts.add(row.destination_account)

    for account in endpoint_accounts:
        row = score_map.get(account, {})
        raw_score = row.get(score_key)
        score = 0.0 if raw_score is None else float(raw_score)
        verdict = decision_from_score(score, threshold, current_hold_threshold())
        add_node(
            f"account:{account}",
            "account",
            account,
            risk_score=score,
            flagged=score >= threshold,
            ring_id=rings.get(account),
            split=row.get("split"),
            hard_negative=bool(row.get("is_hard_negative")),
            decision=verdict["decision"],
            message=verdict["message"],
        )

    for row in tx.itertuples(index=False):
        if row.source_account not in visible_accounts and row.destination_account not in visible_accounts:
            continue
        source_score = float(score_map.get(row.source_account, {}).get(score_key, 0.0))
        destination_score = float(score_map.get(row.destination_account, {}).get(score_key, 0.0))
        verdict = transaction_decision(source_score, destination_score, threshold, current_hold_threshold())
        add_node(f"device:{row.device_id}", "device", row.device_id)
        add_node(f"beneficiary:{row.beneficiary_id}", "beneficiary", row.beneficiary_id)
        add_node(
            f"transaction:{row.transaction_id}",
            "transaction",
            row.transaction_id,
            amount=float(row.amount),
            timestamp=row.timestamp,
            decision=verdict["decision"],
            message=verdict["message"],
            flagged=verdict["fraud_detected"],
        )
        edge_fields = {
            "amount": float(row.amount),
            "timestamp": row.timestamp,
            "transaction_id": row.transaction_id,
            "decision": verdict["decision"],
            "message": verdict["message"],
        }
        if "account" in allowed and "transaction" in allowed:
            edges.append({"id": f"sent:{row.transaction_id}", "source": f"account:{row.source_account}", "target": f"transaction:{row.transaction_id}", "type": "SENT", **edge_fields})
            edges.append({"id": f"recv:{row.transaction_id}", "source": f"transaction:{row.transaction_id}", "target": f"account:{row.destination_account}", "type": "RECEIVED", **edge_fields})
        elif "account" in allowed:
            edges.append({"id": f"pay:{row.transaction_id}", "source": f"account:{row.source_account}", "target": f"account:{row.destination_account}", "type": "TRANSFER", **edge_fields})
        if "account" in allowed and "device" in allowed:
            edges.append({"id": f"dev:{row.transaction_id}", "source": f"account:{row.source_account}", "target": f"device:{row.device_id}", "type": "USED_DEVICE", **edge_fields})
        if "account" in allowed and "beneficiary" in allowed:
            edges.append({"id": f"ben:{row.transaction_id}", "source": f"account:{row.source_account}", "target": f"beneficiary:{row.beneficiary_id}", "type": "LINKED_BENEFICIARY", **edge_fields})

    # Drop edges whose endpoints were filtered out.
    node_ids = set(nodes)
    edges = [edge for edge in edges if edge["source"] in node_ids and edge["target"] in node_ids]
    node_list = list(nodes.values())
    truncated = False
    if len(node_list) > 400:
        truncated = True
        keep = {node["id"] for node in node_list if node["type"] == "account"}
        keep.update(node["id"] for node in node_list if node["type"] != "account" and len(keep) < 400)
        node_list = [node for node in node_list if node["id"] in keep][:400]
        kept = {node["id"] for node in node_list}
        edges = [edge for edge in edges if edge["source"] in kept and edge["target"] in kept]
    return {
        "nodes": node_list,
        "edges": edges,
        "rings": rings,
        "threshold": threshold,
        "model_name": model_name,
        "truncated": truncated,
        "node_limit": 400,
    }
