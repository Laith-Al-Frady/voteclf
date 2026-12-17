"""Drop one column from each highly correlated pair.

``order=reverse`` (RapidMiner default): scan last-to-first and drop the
later index in that scan (the earlier original column).
``order=forward``: scan first-to-last and drop the later original column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _means_and_sigmas(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_cols = x.shape[1]
    means = np.empty(n_cols, dtype=np.float64)
    sigmas = np.empty(n_cols, dtype=np.float64)
    for j in range(n_cols):
        col = x[:, j]
        valid = col[~np.isnan(col)]
        count = valid.size
        if count == 0:
            means[j] = np.nan
            sigmas[j] = 0.0
            continue
        total = valid.sum()
        means[j] = total / count
        if count <= 1:
            sigmas[j] = 0.0
            continue
        squared_sum = np.dot(valid, valid)
        variance = (squared_sum - total * total / count) / (count - 1)
        if variance < 0:
            variance = 0.0
        sigmas[j] = np.sqrt(variance)
    return means, sigmas


def _pearson_matrix(x: np.ndarray, means: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    n_rows, n_cols = x.shape
    centered = x - means
    cov = centered.T @ centered / (n_rows - 1)
    denom = sigmas[:, None] * sigmas[None, :]
    corr = np.empty_like(cov)
    zero = denom == 0.0
    corr[zero] = cov[zero]
    corr[~zero] = cov[~zero] / denom[~zero]
    np.fill_diagonal(corr, 1.0)
    return corr


def remove_correlated_attributes(
    frame: pd.DataFrame,
    correlation: float = 0.99,
    label_column: str | None = None,
    order: str = "reverse",
) -> pd.DataFrame:
    feature_cols = [c for c in frame.columns if c != label_column]
    if len(feature_cols) < 2:
        return frame
    x = frame[feature_cols].to_numpy(dtype=np.float64, copy=False)
    means, sigmas = _means_and_sigmas(x)
    corr = np.abs(_pearson_matrix(x, means, sigmas))

    m = len(feature_cols)
    if str(order).lower() in {"forward", "regular"}:
        attribute_index = list(range(m))
    else:
        attribute_index = [m - 1 - i for i in range(m)]
    remove = [False] * m
    for i in range(m - 1):
        if remove[attribute_index[i]]:
            continue
        for j in range(i + 1, m):
            if remove[attribute_index[j]]:
                continue
            if corr[attribute_index[i], attribute_index[j]] >= correlation:
                remove[attribute_index[j]] = True

    keep = [feature_cols[k] for k in range(m) if not remove[k]]
    if label_column is not None and label_column in frame.columns:
        keep.append(label_column)
    return frame.loc[:, keep]
