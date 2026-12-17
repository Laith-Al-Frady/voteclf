"""Encode labels to 0..K-1 in a chosen order (vote ties follow this order)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def canonicalize(series: pd.Series) -> pd.Series:
    """Turn 1.0 / numpy ints into plain Python ints so train and test match."""

    def _one(value: Any) -> Any:
        if pd.isna(value):
            return value
        if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, (np.floating, float)) and float(value).is_integer():
            return int(value)
        text = str(value).strip()
        try:
            return int(text)
        except ValueError:
            return text

    return series.map(_one)


def build_order(
    train_labels: pd.Series,
    class_order: str = "first_seen",
    class_map: dict | None = None,
) -> list[Any]:
    """Return the list of original label values in mapping order."""
    train_labels = canonicalize(train_labels)
    if class_order == "first_seen":
        seen: list[Any] = []
        for value in train_labels:
            if value not in seen and pd.notna(value):
                seen.append(value)
        return seen
    if class_order == "sorted":
        return sorted({v for v in train_labels if pd.notna(v)}, key=_sort_key)
    if class_order == "listed":
        if not class_map:
            raise ValueError("class_order=listed requires class_map in the config")
        return [_coerce_key(k) for k in class_map.keys()]
    raise ValueError("class_order must be first_seen, sorted, or listed")


def encode(series: pd.Series, order: list[Any]) -> pd.Series:
    series = canonicalize(series)
    index = {value: i for i, value in enumerate(order)}
    missing = {v for v in series.dropna().unique() if v not in index}
    if missing:
        raise ValueError(f"labels not in class order: {sorted(missing, key=_sort_key)}")
    return series.map(index)


def names_for(order: list[Any], class_map: dict | None) -> dict[int, str]:
    """Index 0..K-1 -> display name."""
    mapping = class_map or {}
    out = {}
    for i, original in enumerate(order):
        key = str(original)
        alt = original
        if original in mapping:
            out[i] = str(mapping[original]).strip()
        elif key in mapping:
            out[i] = str(mapping[key]).strip()
        else:
            out[i] = str(alt)
    return out


def _coerce_key(key: Any) -> Any:
    text = str(key)
    try:
        return int(text)
    except ValueError:
        return key


def _sort_key(value: Any):
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))
