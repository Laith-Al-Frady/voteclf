"""Keep features whose uncertainty weight is at least a threshold."""

from __future__ import annotations

import math

import pandas as pd


def select_by_weights(
    frame: pd.DataFrame,
    weights: pd.Series,
    weight: float = 0.03,
    label_column: str | None = None,
) -> pd.DataFrame:
    keep: list[str] = []
    for column in frame.columns:
        if column == label_column:
            keep.append(column)
            continue
        w = float(weights[column]) if column in weights.index else math.nan
        if math.isnan(w):
            continue
        if abs(w) >= weight:
            keep.append(column)
    return frame.loc[:, keep]
