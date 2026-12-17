"""Accuracy, weighted-mean recall, weighted-mean precision."""

from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(y_true == y_pred))


def _confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    table = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        table[int(t), int(p)] += 1.0
    return table


def weighted_mean_recall(y_true, y_pred, n_classes: int) -> float:
    table = _confusion(y_true, y_pred, n_classes)
    recalls = []
    for c in range(n_classes):
        denom = table[c].sum()
        recalls.append(0.0 if denom == 0 else table[c, c] / denom)
    return float(np.mean(recalls))


def weighted_mean_precision(y_true, y_pred, n_classes: int) -> float:
    table = _confusion(y_true, y_pred, n_classes)
    precisions = []
    for c in range(n_classes):
        denom = table[:, c].sum()
        precisions.append(0.0 if denom == 0 else table[c, c] / denom)
    return float(np.mean(precisions))
