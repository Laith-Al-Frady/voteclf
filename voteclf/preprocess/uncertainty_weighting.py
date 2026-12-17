"""Score each feature by symmetrical uncertainty with the label.

Numeric columns are cut into equal-width bins first. Weights are then
min-max normalised to [0, 1].
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

IS_ZERO = 1e-6


def _is_equal(d1: float, d2: float) -> bool:
    if math.isnan(d1) and math.isnan(d2):
        return True
    if math.isnan(d1) or math.isnan(d2):
        return False
    return abs(d1 - d2) < IS_ZERO


def _entropy(value: float) -> float:
    if abs(value) < IS_ZERO:
        return 0.0
    return value * math.log(value)


def symmetrical_uncertainty(matrix: np.ndarray) -> float:
    n_rows, n_cols = matrix.shape
    column_entropy = 0.0
    total = 0.0
    for col in range(n_cols):
        column_sum = float(matrix[:, col].sum())
        column_entropy += _entropy(column_sum)
        total += column_sum
    column_entropy -= _entropy(total)

    row_entropy = 0.0
    entropy_for_rows = 0.0
    for row in range(n_rows):
        row_sum = 0.0
        for col in range(n_cols):
            cell = float(matrix[row, col])
            row_sum += cell
            entropy_for_rows += _entropy(cell)
        row_entropy += _entropy(row_sum)
    entropy_for_rows -= row_entropy
    row_entropy -= _entropy(total)
    information_gain = column_entropy - entropy_for_rows
    if _is_equal(column_entropy, 0.0) or _is_equal(row_entropy, 0.0):
        return 0.0
    return 2.0 * (information_gain / (column_entropy + row_entropy))


def _equal_width_bins(values: np.ndarray, number_of_bins: int) -> np.ndarray:
    valid = values[~np.isnan(values)]
    bins = np.full(values.shape[0], np.nan, dtype=np.float64)
    if valid.size == 0:
        return bins
    vmin = float(valid.min())
    vmax = float(valid.max())
    edges = np.empty(number_of_bins, dtype=np.float64)
    for b in range(number_of_bins - 1):
        edges[b] = vmin + ((b + 1) / number_of_bins) * (vmax - vmin)
    edges[number_of_bins - 1] = np.inf
    assigned = np.digitize(values, edges[:-1], right=True).astype(np.float64)
    assigned[np.isnan(values)] = np.nan
    return assigned


def weight_by_uncertainty(
    frame: pd.DataFrame,
    label_column: str,
    number_of_bins: int = 3,
    normalize: bool = True,
    n_classes: int | None = None,
) -> pd.Series:
    y = frame[label_column].to_numpy()
    if n_classes is None:
        n_classes = int(np.nanmax(y)) + 1
    weights: dict[str, float] = {}
    for column in frame.columns:
        if column == label_column:
            continue
        values = frame[column].to_numpy(dtype=np.float64, copy=False)
        if pd.api.types.is_numeric_dtype(frame[column]):
            binned = _equal_width_bins(values, number_of_bins)
            n_attr = number_of_bins
        else:
            binned = values.astype(np.float64)
            n_attr = int(np.nanmax(binned)) + 1
        counters = np.zeros((n_attr, n_classes), dtype=np.float64)
        for attr_val, lab in zip(binned, y):
            attr_idx = 0 if np.isnan(attr_val) else int(attr_val)
            lab_idx = 0 if np.isnan(lab) else int(lab)
            if 0 <= attr_idx < n_attr and 0 <= lab_idx < n_classes:
                counters[attr_idx, lab_idx] += 1.0
        weights[column] = symmetrical_uncertainty(counters)

    series = pd.Series(weights, dtype=np.float64)
    if normalize and len(series):
        abs_w = series.abs()
        wmin = float(abs_w.min())
        wmax = float(abs_w.max())
        diff = wmax - wmin
        if diff == 0.0:
            series = pd.Series(1.0, index=series.index)
        else:
            series = (abs_w - wmin) / diff
    return series
