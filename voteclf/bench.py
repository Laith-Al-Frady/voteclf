"""Original vs Reduced features: accuracy plus timings that can be reported.

Prediction time is the whole test set through SVM + GLM + LVQ + vote: untimed
warm-up passes first, then the median of ``repeats`` passes, against a fresh
one-thread H2O server. Model training and file loading are not included.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from voteclf.data import load_split
from voteclf.env import describe
from voteclf.labels import build_order, encode
from voteclf.models import GLVQModel, majority_vote, make_glm, make_svm
from voteclf.preprocess import run_preprocess

WARMUP = 2
FS_REPEATS = 3
NOISY = 1.25  # slowest / fastest pass above this: timings are not reportable


def run_bench(
    cfg: dict[str, Any],
    train_path: str | Path | None,
    test_path: str | Path | None,
    out_dir: str | Path,
    uci_root: str | Path | None = None,
    repeats: int = 7,
    title: str | None = None,
) -> bool:
    """Write bench.yaml and bench.md. Return False when ``expected`` is missed."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if str((cfg.get("vote") or {}).get("mode", "majority")).lower() != "majority":
        raise ValueError("bench supports majority vote only")

    label = cfg["label"]
    train, test = load_split(train_path, test_path, uci_root=uci_root, label=label)
    order = build_order(train[label], cfg.get("class_order", "first_seen"), cfg.get("class_map") or None)
    train[label] = encode(train[label], order)
    test[label] = encode(test[label], order)

    fs_times = []
    for _ in range(FS_REPEATS):
        t0 = perf_counter()
        selected, _, _ = run_preprocess(train, cfg)
        fs_times.append(perf_counter() - t0)

    report: dict[str, Any] = {"n_train": len(train), "n_test": len(test), "repeats": repeats}
    java = None
    for name, table in (("original", train), ("reduced", selected)):
        features = [c for c in table.columns if c != label]
        print(f"{name}: {len(features)} features, training ...", flush=True)
        row, java = _measure(
            cfg,
            table[features].to_numpy(dtype=np.float64),
            train[label].to_numpy(dtype=np.int64),
            test[features].to_numpy(dtype=np.float64),
            test[label].to_numpy(dtype=np.int64),
            len(order),
            repeats,
        )
        row["fs_time_s"] = round(median(fs_times), 3) if name == "reduced" else None
        if name == "reduced":
            row["fs_min_max_s"] = [round(min(fs_times), 3), round(max(fs_times), 3)]
        report[name] = row

    report["environment"] = describe(java)
    expected = cfg.get("expected")
    ok, lines = _compare(report, expected)
    report["published"] = expected
    report["check"] = lines

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.yaml").write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
    table_md = results_tables({title or "Data": report})
    (out / "bench.md").write_text(table_md, encoding="utf-8")
    print("\n" + table_md)
    print("\n".join(lines))
    for name in ("original", "reduced"):
        for key in ("fs_min_max_s", "predict_min_max_s"):
            low, high = report[name].get(key, (1, 1))
            if high > NOISY * low:
                print(f"warning: noisy timing, {name} {key} = {low} .. {high}; close other programs and rerun")
    print(f"\nwrote {out}/bench.yaml and bench.md")
    return ok


def _measure(cfg, x_train, y_train, x_test, y_test, n_classes: int, repeats: int):
    glm = make_glm(cfg)
    try:
        models = {"svm": make_svm(cfg), "glm": glm, "lvq": GLVQModel(cfg)}
        for model in models.values():
            model.fit(x_train, y_train)

        def one_pass():
            t0 = perf_counter()
            preds = {k: m.predict(x_test).astype(np.int64) for k, m in models.items()}
            preds["vote"] = majority_vote(np.column_stack(list(preds.values())), n_classes)
            return preds, perf_counter() - t0

        for _ in range(WARMUP):
            one_pass()
        times = []
        for _ in range(repeats):
            preds, seconds = one_pass()
            times.append(seconds)
    finally:
        glm.shutdown()

    total = median(times)
    correct = {k: int(np.sum(p == y_test)) for k, p in preds.items()}
    return {
        "features": int(x_train.shape[1]),
        "predict_total_s": round(total, 3),
        "predict_min_max_s": [round(min(times), 3), round(max(times), 3)],
        "per_sample_ms": round(1000.0 * total / len(y_test), 3),
        "correct": correct,
        "vote_accuracy": round(correct["vote"] / len(y_test), 6),
    }, glm.java_version


def _compare(report: dict[str, Any], expected: dict[str, Any] | None) -> tuple[bool, list[str]]:
    if not expected:
        return True, ["own data or settings: no published numbers to compare with"]
    tolerance = int(expected.get("tolerance", 0))
    ok = True
    lines = []
    for name in ("original", "reduced"):
        want = expected.get(name)
        if not want:
            continue
        got = report[name]
        diff = got["correct"]["vote"] - int(want["correct"])
        good = got["features"] == int(want["features"]) and abs(diff) <= tolerance
        ok &= good
        status = "MISMATCH" if not good else "EXACT" if diff == 0 else f"OK within +/-{tolerance}"
        lines.append(
            f"{name}: {status} - features {got['features']} (published {want['features']}), "
            f"vote {got['correct']['vote']} (published {want['correct']})"
        )
    return ok, lines


def results_tables(reports: dict[str, dict[str, Any]]) -> str:
    """Accuracy of every model, then this run next to the published table."""
    accuracy = [
        "### Accuracy of this run",
        "",
        "| Dataset | | Features | SVM | GLM | LVQ | **Vote** |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    table = [
        "### Results table",
        "",
        "| Dataset | | Source | Features | FS time (s) | Total prediction time (s) | Avg (ms/sample) | Vote |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for title, report in reports.items():
        n = report["n_test"]
        for name in ("original", "reduced"):
            run = report[name]
            row = f"| {title} | {name.capitalize()} |"
            cells = " | ".join(_accuracy(run["correct"][m], n) for m in ("svm", "glm", "lvq", "vote"))
            accuracy.append(f"{row} {run['features']} | {cells} |")
            table.append(
                f"{row} This run | {run['features']} | {_seconds(run['fs_time_s'])} "
                f"| {_seconds(run['predict_total_s'])} | {_seconds(run['per_sample_ms'])} "
                f"| {_accuracy(run['correct']['vote'], n)} |"
            )
            paper = (report.get("published") or {}).get(name)
            if paper:
                table.append(
                    f"{row} Published | {paper['features']} | {_seconds(paper.get('fs_time_s'))} "
                    f"| {_seconds(paper.get('predict_total_s'))} | {_seconds(paper.get('per_sample_ms'))} "
                    f"| {_accuracy(paper['correct'], n)} |"
                )
    return "\n".join(accuracy + [""] + table) + "\n"


def _accuracy(correct: int, n: int) -> str:
    return f"{100 * correct / n:.2f}% ({correct}/{n})"


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"
