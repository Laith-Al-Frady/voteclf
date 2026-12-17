"""Majority vote. Ties go to the first class in mapping order."""

from __future__ import annotations

import numpy as np


def majority_vote(predictions: np.ndarray, n_classes: int) -> np.ndarray:
    """predictions shape (n_samples, n_learners), integer labels 0..K-1."""
    n = predictions.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        counts = np.zeros(n_classes, dtype=np.int64)
        for pred in predictions[i]:
            counts[int(pred)] += 1
        out[i] = int(np.argmax(counts))
    return out


def weighted_soft_vote(probas: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Average predict_proba arrays with weights, then take argmax."""
    acc = None
    total = 0.0
    for proba, weight in zip(probas, weights):
        if weight <= 0:
            continue
        scaled = np.asarray(proba, dtype=np.float64) * float(weight)
        acc = scaled if acc is None else acc + scaled
        total += float(weight)
    if acc is None or total <= 0:
        raise ValueError("soft vote needs at least one positive weight")
    return np.argmax(acc / total, axis=1).astype(np.int64)
