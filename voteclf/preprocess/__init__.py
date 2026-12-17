"""Train-only feature chain. Test rows keep the same column names (no re-filter).

Stage order comes from ``preprocess.order`` in YAML
(``correlation``, ``uncertainty``, ``quantile``).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from voteclf.preprocess.correlation_filter import remove_correlated_attributes
from voteclf.preprocess.quantile_filter import filter_features
from voteclf.preprocess.uncertainty_weighting import weight_by_uncertainty
from voteclf.preprocess.weight_selection import select_by_weights

DEFAULT_ORDER = ("quantile", "correlation", "uncertainty")
KNOWN_STAGES = frozenset(DEFAULT_ORDER)


def _quantile_percentage(p: dict[str, Any]) -> float:
    if "quantile_percentage" in p:
        return float(p["quantile_percentage"])
    return float(p.get("quantile", 0.02))


def run_preprocess(train: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    label = cfg["label"]
    p = cfg["preprocess"]
    n_classes = int(train[label].nunique())
    counts = {"n_raw": sum(c != label for c in train.columns)}
    order = p.get("order") or list(DEFAULT_ORDER)
    if isinstance(order, str):
        order = [part.strip() for part in order.split(",")]
    unknown = [name for name in order if name not in KNOWN_STAGES]
    if unknown:
        raise ValueError(
            f"unknown preprocess.order stage {unknown}. "
            "use correlation, uncertainty, quantile"
        )

    selected = train
    weights = pd.Series(dtype=float)

    for stage in order:
        if stage == "correlation":
            selected = remove_correlated_attributes(
                selected,
                correlation=float(p["correlation"]),
                label_column=label,
                order=str(p.get("correlation_order", "reverse")),
            )
            counts["after_correlation"] = sum(c != label for c in selected.columns)
        elif stage == "uncertainty":
            weights = weight_by_uncertainty(
                selected,
                label_column=label,
                number_of_bins=int(p["uncertainty_bins"]),
                normalize=True,
                n_classes=n_classes,
            )
            selected = select_by_weights(
                selected, weights, weight=float(p["select_weight"]), label_column=label
            )
            counts["after_weight_select"] = sum(c != label for c in selected.columns)
        else:
            selected = filter_features(
                selected,
                percentage=_quantile_percentage(p),
                threshold=float(p.get("quantile_threshold", 0.0)),
                label_column=label,
            )
            counts["after_quantile"] = sum(c != label for c in selected.columns)

    if weights.empty:
        feats = [c for c in selected.columns if c != label]
        weights = pd.Series(1.0, index=feats)
    return selected, weights, counts
