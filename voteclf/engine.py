"""Fit the configured learners on filtered train features and vote on test."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import yaml

from voteclf.data import load_split
from voteclf.env import describe
from voteclf.labels import build_order, encode, names_for
from voteclf.metrics import accuracy, weighted_mean_precision, weighted_mean_recall
from voteclf.models.glm import make_glm
from voteclf.models.lvq import GLVQModel
from voteclf.models.rf import make_rf
from voteclf.models.svm import make_svm
from voteclf.models.vote import majority_vote, weighted_soft_vote
from voteclf.preprocess import run_preprocess


def _enabled(section: dict[str, Any] | None, default: bool = True) -> bool:
    if not section:
        return default
    return bool(section.get("enabled", default))


def run(
    cfg: dict[str, Any],
    train_path: str | Path | None,
    test_path: str | Path | None,
    out_dir: str | Path,
    uci_root: str | Path | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    label = cfg["label"]
    data_cfg = cfg.get("data") or {}
    train, test = load_split(
        train_path,
        test_path,
        uci_root=uci_root or data_cfg.get("uci"),
        label=label,
    )
    if label not in train.columns or label not in test.columns:
        raise KeyError(f"label column {label!r} is missing from train or test")

    order = build_order(train[label], cfg.get("class_order", "first_seen"), cfg.get("class_map") or None)
    names = names_for(order, cfg.get("class_map") or None)
    n_classes = len(order)

    train = train.copy()
    test = test.copy()
    train[label] = encode(train[label], order)
    test[label] = encode(test[label], order)

    selected, weights, counts = run_preprocess(train, cfg)
    features = [c for c in selected.columns if c != label]
    missing = [c for c in features if c not in test.columns]
    if missing:
        raise KeyError(f"test table is missing selected features: {missing[:8]}")

    x_train = selected[features].to_numpy(dtype=np.float64)
    y_train = selected[label].to_numpy(dtype=np.int64)
    x_test = test[features].to_numpy(dtype=np.float64)
    y_test = test[label].to_numpy(dtype=np.int64)

    train_s: dict[str, float] = {}
    infer_s: dict[str, float] = {}
    preds: dict[str, np.ndarray] = {}
    probas: dict[str, np.ndarray] = {}
    vote_cfg = cfg.get("vote") or {}
    soft = str(vote_cfg.get("mode", "majority")).lower() == "soft"
    if soft:
        cfg.setdefault("svm", {})["probability"] = True

    fitted: dict[str, Any] = {}

    t0 = perf_counter()
    svm = make_svm(cfg)
    svm.fit(x_train, y_train)
    train_s["svm"] = perf_counter() - t0
    fitted["svm"] = svm

    if _enabled(cfg.get("glm"), True):
        t0 = perf_counter()
        glm = make_glm(cfg)
        glm.fit(x_train, y_train)
        train_s["glm"] = perf_counter() - t0
        fitted["glm"] = glm

    if _enabled(cfg.get("lvq"), True):
        t0 = perf_counter()
        lvq = GLVQModel(cfg)
        lvq.fit(x_train, y_train)
        train_s["lvq"] = perf_counter() - t0
        fitted["lvq"] = lvq

    if _enabled(cfg.get("rf"), False):
        t0 = perf_counter()
        forest = make_rf(cfg)
        forest.fit(x_train, y_train)
        train_s["rf"] = perf_counter() - t0
        fitted["rf"] = forest

    def _predict_all() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
        local_preds: dict[str, np.ndarray] = {}
        local_probas: dict[str, np.ndarray] = {}
        t0 = perf_counter()
        local_preds["svm"] = fitted["svm"].predict(x_test).astype(np.int64)
        if soft:
            local_probas["svm"] = _align_proba(
                fitted["svm"].predict_proba(x_test), fitted["svm"].classes_, n_classes
            )
        infer_s["svm"] = perf_counter() - t0

        if "glm" in fitted:
            t0 = perf_counter()
            local_preds["glm"] = fitted["glm"].predict(x_test).astype(np.int64)
            infer_s["glm"] = perf_counter() - t0

        if "lvq" in fitted:
            t0 = perf_counter()
            local_preds["lvq"] = fitted["lvq"].predict(x_test).astype(np.int64)
            infer_s["lvq"] = perf_counter() - t0

        if "rf" in fitted:
            t0 = perf_counter()
            local_preds["rf"] = fitted["rf"].predict(x_test).astype(np.int64)
            if soft:
                local_probas["rf"] = _align_proba(
                    fitted["rf"].predict_proba(x_test), fitted["rf"].classes_, n_classes
                )
            infer_s["rf"] = perf_counter() - t0

        names_now = [name for name in ("svm", "glm", "lvq", "rf") if name in local_preds]
        t0 = perf_counter()
        if soft:
            vote_weights = vote_cfg.get("weights") or {}
            voted = weighted_soft_vote(
                [local_probas[name] for name in names_now if name in local_probas],
                [float(vote_weights.get(name, 0.0)) for name in names_now if name in local_probas],
            )
        else:
            stacked = np.column_stack([local_preds[name] for name in names_now])
            voted = majority_vote(stacked, n_classes)
        infer_s["vote"] = perf_counter() - t0
        return local_preds, local_probas, voted

    preds, probas, vote_pred = _predict_all()
    _predict_all()
    java = getattr(fitted.get("glm"), "java_version", None)
    if "glm" in fitted:
        fitted["glm"].shutdown()

    n_test = int(len(y_test))
    infer_total = sum(infer_s.values())
    train_total = sum(train_s.values())

    learners = {name: _scores(y_test, pred, n_classes) for name, pred in preds.items()}
    learners["vote"] = _scores(y_test, vote_pred, n_classes)

    report = {
        "glm_backend": "h2o" if "glm" in preds else "off",
        "n_train": int(len(train)),
        "n_test": n_test,
        "n_classes": n_classes,
        "class_order": [names[i] for i in range(n_classes)],
        "features": counts,
        "timings_s": {
            "train": {k: round(v, 3) for k, v in train_s.items()} | {"total": round(train_total, 3)},
            "infer": {k: round(v, 4) for k, v in infer_s.items()}
            | {
                "total": round(infer_total, 4),
                "per_sample_ms": round(1000.0 * infer_total / max(n_test, 1), 4),
            },
        },
        "learners": learners,
        "environment": describe(java),
    }

    weights.sort_values(ascending=False).to_csv(out / "feature_weights.csv", header=["weight"])
    pd.Series(features).to_csv(out / "selected_features.csv", index=False, header=["feature"])
    pred_cols = {"true": [names[int(v)] for v in y_test]}
    for name, pred in preds.items():
        pred_cols[name] = [names[int(v)] for v in pred]
    pred_cols["vote"] = [names[int(v)] for v in vote_pred]
    pred_frame = pd.DataFrame(pred_cols)
    pred_frame.to_csv(out / "predictions.csv", index=False)
    (out / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
    return report


def _align_proba(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    aligned = np.zeros((len(proba), n_classes), dtype=np.float64)
    for col, cls in enumerate(classes):
        aligned[:, int(cls)] = proba[:, col]
    return aligned


def _scores(y_true, y_pred, n_classes: int) -> dict[str, float]:
    return {
        "accuracy": round(accuracy(y_true, y_pred), 6),
        "weighted_mean_recall": round(weighted_mean_recall(y_true, y_pred, n_classes), 6),
        "weighted_mean_precision": round(weighted_mean_precision(y_true, y_pred, n_classes), 6),
        "correct": int(np.sum(y_true == y_pred)),
        "n": int(len(y_true)),
    }
