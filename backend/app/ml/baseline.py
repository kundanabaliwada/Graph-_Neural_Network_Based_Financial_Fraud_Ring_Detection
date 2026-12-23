"""Non-graph baseline on the same account features and splits as GraphSAGE."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def train_baseline(features: np.ndarray, labels: np.ndarray, seed: int, kind: str = "random_forest"):
    if kind == "logistic_regression":
        model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=seed)
    else:
        model = RandomForestClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    model.fit(features, labels)
    return model


def predict_baseline(model, features: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    scores = model.decision_function(features)
    return 1.0 / (1.0 + np.exp(-scores))


def save_baseline(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_baseline(path: Path):
    return joblib.load(path)
