"""Leakage-safe account splits."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def ring_holdout_split(
    account_ids: list[str],
    labels: list[int],
    ring_by_account: dict[str, str],
    seed: int,
) -> dict[str, list[str]]:
    """Hold out whole fraud rings. Ring ids choose the split and are not model features."""
    rings = sorted({ring_by_account[acc] for acc in account_ids if ring_by_account.get(acc)})
    if len(rings) < 2:
        raise ValueError("Ring holdout needs at least two fraud rings.")
    rng = np.random.default_rng(seed)
    held_out = str(rng.choice(rings))
    test_ids = [acc for acc in account_ids if ring_by_account.get(acc) == held_out]
    remaining = [acc for acc in account_ids if acc not in set(test_ids)]
    remaining_labels = [labels[account_ids.index(acc)] for acc in remaining]
    inner = stratified_account_split(remaining, remaining_labels, seed)
    # Keep a negative sample in the held-out evaluation so precision is defined.
    negatives = [acc for acc in remaining if labels[account_ids.index(acc)] == 0]
    rng.shuffle(negatives)
    test_ids = sorted(test_ids + negatives[: max(len(test_ids), 1)])
    train_ids = [acc for acc in inner["train"] if acc not in set(test_ids)]
    val_ids = [acc for acc in inner["validation"] + inner["test"] if acc not in set(test_ids)]
    return {"train": sorted(train_ids), "validation": sorted(val_ids), "test": sorted(test_ids), "held_out_ring": held_out}


def stratified_account_split(
    account_ids: list[str],
    labels: list[int],
    seed: int,
) -> dict[str, list[str]]:
    ids = np.array(account_ids)
    y = np.array(labels)
    if len(ids) < 10:
        raise ValueError("At least 10 labeled accounts are required for a held-out split.")
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    if positives < 3 or negatives < 3:
        raise ValueError("Need at least 3 positive and 3 negative labeled accounts to split safely.")

    stratify = y if positives >= 6 and negatives >= 6 else None
    train_ids, temp_ids, train_y, temp_y = train_test_split(
        ids, y, test_size=0.4, random_state=seed, stratify=stratify
    )
    temp_stratify = temp_y if len(set(temp_y.tolist())) > 1 and min(np.bincount(temp_y)) >= 2 else None
    val_ids, test_ids, _, _ = train_test_split(
        temp_ids, temp_y, test_size=0.5, random_state=seed, stratify=temp_stratify
    )
    split = {
        "train": sorted(train_ids.tolist()),
        "validation": sorted(val_ids.tolist()),
        "test": sorted(test_ids.tolist()),
    }
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["train"]).isdisjoint(split["test"])
    assert set(split["validation"]).isdisjoint(split["test"])
    return split
