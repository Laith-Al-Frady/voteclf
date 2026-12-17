"""Random forest learner (sklearn). Used when ``rf.enabled`` is true."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier


def make_rf(cfg: dict[str, Any]) -> RandomForestClassifier:
    p = cfg.get("rf") or {}
    max_features = p.get("max_features", "sqrt")
    if isinstance(max_features, str) and max_features.replace(".", "", 1).isdigit():
        max_features = float(max_features)
    return RandomForestClassifier(
        n_estimators=int(p.get("n_estimators", 1200)),
        max_features=max_features,
        min_samples_leaf=int(p.get("min_samples_leaf", 1)),
        bootstrap=bool(p.get("bootstrap", True)),
        random_state=int(p.get("seed", cfg.get("seed", 2001))),
        n_jobs=int(p.get("n_jobs", -1)),
    )
