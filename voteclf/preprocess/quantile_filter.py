"""Drop numeric features that are almost always below a threshold.

A column is kept when (count of values >= threshold) / n >= percentage.
The label column is never dropped. Column order is preserved.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def filter_features(
    frame: pd.DataFrame,
    percentage: float = 0.02,
    threshold: float = 0.0,
    label_column: str | None = None,
) -> pd.DataFrame:
    keep: list[str] = []
    n = len(frame)
    for column in frame.columns:
        if column == label_column:
            keep.append(column)
            continue
        series = frame[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            keep.append(column)
            continue
        values = series.to_numpy(dtype=np.float64, copy=False)
        n_ge = np.sum(values >= threshold)
        if n_ge / n >= percentage:
            keep.append(column)
    return frame.loc[:, keep]
