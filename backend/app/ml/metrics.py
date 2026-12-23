"""Evaluation metrics that report undefined values honestly."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return float(num / den)


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    y_pred = (scores >= threshold).astype(int)
    if len(y_true) == 0:
        return {
            "threshold": threshold,
            "precision": None,
            "recall": None,
            "f1": None,
            "pr_auc": None,
            "support": 0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "false_positives": 0,
            "undefined_reason": "No labeled rows in this split.",
        }

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is None or recall is None or (precision + recall) == 0:
        f1 = None if precision is None or recall is None else 0.0
    else:
        f1 = float(2 * precision * recall / (precision + recall))

    pr_auc = None
    pr_auc_reason = None
    roc_auc = None
    roc_auc_reason = None
    curves = {"precision_recall": [], "roc": []}
    if len(np.unique(y_true)) < 2:
        pr_auc_reason = "PR-AUC is undefined because the split contains only one class."
        roc_auc_reason = "ROC-AUC is undefined because the split contains only one class."
    else:
        pr_auc = float(average_precision_score(y_true, scores))
        roc_auc = float(roc_auc_score(y_true, scores))
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, scores)
        fpr, tpr, _ = roc_curve(y_true, scores)
        curves = {
            "precision_recall": _sample_curve(recall_curve, precision_curve, "recall", "precision"),
            "roc": _sample_curve(fpr, tpr, "fpr", "tpr"),
        }

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "pr_auc_reason": pr_auc_reason,
        "roc_auc": roc_auc,
        "roc_auc_reason": roc_auc_reason,
        "curves": curves,
        "support": int(len(y_true)),
        "positives": int(y_true.sum()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "false_positives": int(fp),
    }


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> dict:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    if len(y_true) == 0 or k <= 0:
        return {"k": k, "precision_at_k": None, "reason": "Precision@K is undefined for an empty split."}
    k = min(k, len(y_true))
    order = np.argsort(-scores)[:k]
    return {"k": int(k), "precision_at_k": float(y_true[order].mean()), "hits": int(y_true[order].sum())}


def hard_negative_report(account_ids: list[str], y_pred_accounts: set[str], hard_negative_ids: set[str]) -> dict:
    scoped = [acc for acc in account_ids if acc in hard_negative_ids]
    if not scoped:
        return {
            "hard_negative_count": 0,
            "false_positives": 0,
            "false_positive_rate": None,
            "false_positive_accounts": [],
            "reason": "No hard-negative accounts were present in this evaluation split.",
        }
    fps = sorted(acc for acc in scoped if acc in y_pred_accounts)
    return {
        "hard_negative_count": len(scoped),
        "false_positives": len(fps),
        "false_positive_rate": float(len(fps) / len(scoped)),
        "false_positive_accounts": fps,
    }


def _sample_curve(x_values, y_values, x_name: str, y_name: str, limit: int = 40) -> list[dict]:
    if len(x_values) == 0:
        return []
    if len(x_values) <= limit:
        indexes = range(len(x_values))
    else:
        indexes = np.linspace(0, len(x_values) - 1, limit).astype(int)
    return [{x_name: float(x_values[index]), y_name: float(y_values[index])} for index in indexes]


def threshold_sweep(y_true: np.ndarray, scores: np.ndarray, steps: int = 19) -> list[dict]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, steps):
        metrics = classification_metrics(y_true, scores, float(threshold))
        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "false_positives": metrics["false_positives"],
            }
        )
    return rows


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Choose the validation threshold with the best F1. Test labels are not used."""
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 19):
        metrics = classification_metrics(y_true, scores, float(threshold))
        f1 = metrics["f1"]
        if f1 is None:
            continue
        if f1 > best_f1 or (f1 == best_f1 and threshold > best_threshold):
            best_f1 = f1
            best_threshold = round(float(threshold), 4)
    return best_threshold
