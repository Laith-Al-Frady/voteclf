"""YAML process config + dotted --set overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "seed": 2001,
    "label": "Class",
    "class_order": "first_seen",
    "class_map": {},
    "preprocess": {
        "order": ["quantile", "correlation", "uncertainty"],
        "correlation": 0.99,
        "correlation_order": "reverse",
        "uncertainty_bins": 3,
        "select_weight": 0.03,
        "quantile_percentage": 0.02,
        "quantile_threshold": 0.0,
    },
    "svm": {
        "kernel": "poly",
        "degree": 6,
        "gamma": 0.2,
        "C": 128.0,
        "coef0": 4.0,
        "cache_size": 3000,
        "tol": 0.001,
        "probability": False,
        "class_weight": None,
    },
    "glm": {
        "enabled": True,
        "alpha": 0.9,
        "lambda": 1.0e-5,
        "intercept": False,
        "standardize": False,
        "seed": 2001,
        "nthreads": 1,
        "port": 54321,
        "reuse_server": False,
        "max_mem": "4G",
        "jar": "lib/h2o.jar",
    },
    "lvq": {
        "enabled": True,
        "neurons": 85,
        "iterations": 30,
        "alpha": 0.2,
        "measure": "cosine",
        "seed": 2001,
    },
    "rf": {
        "enabled": False,
        "n_estimators": 1200,
        "max_features": "sqrt",
        "min_samples_leaf": 1,
        "bootstrap": True,
        "n_jobs": -1,
        "seed": 2001,
    },
    "vote": {
        "mode": "majority",
        "weights": {},
    },
    "data": {
        "uci": None,
        "train": None,
        "test": None,
    },
}


def _deep_merge(base: dict, extra: dict) -> dict:
    out = deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None) -> dict[str, Any]:
    cfg = deepcopy(DEFAULTS)
    if path is None:
        return cfg
    text = Path(path).read_text(encoding="utf-8")
    loaded = yaml.safe_load(text) or {}
    if not isinstance(loaded, dict):
        raise ValueError("config file must be a mapping")
    cfg = _deep_merge(cfg, loaded)
    loaded_pre = loaded.get("preprocess") or {}
    if isinstance(loaded_pre, dict) and "quantile_percentage" not in loaded_pre and "quantile" in loaded_pre:
        cfg["preprocess"]["quantile_percentage"] = loaded_pre["quantile"]
    return cfg


def apply_set(cfg: dict[str, Any], assignments: list[str]) -> dict[str, Any]:
    """Apply CLI flags like lvq.alpha=0.15 or glm.intercept=true."""
    out = deepcopy(cfg)
    for item in assignments:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.split(".")
        cursor = out
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_scalar(raw)
    return out


def _parse_scalar(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"null", "none"}:
        return None
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    try:
        if "." in raw or "e" in lowered:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw
