"""Command line: fit a YAML process, or copy parameters from a process XML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from threadpoolctl import threadpool_limits

from voteclf.bench import run_bench
from voteclf.config import apply_set, load_config
from voteclf.engine import run
from voteclf.fetch import ensure
from voteclf.uci import is_uci_root
from voteclf.xml_import import config_from_xml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="voteclf",
        description="Vote ensemble: filters + SVM + H2O GLM + GLVQ (needs a JRE).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="train on a YAML config and score a test table")
    fit.add_argument("--config", "-c", help="YAML process file")
    fit.add_argument(
        "--uci",
        help="UCI HAR or HAPT folder/zip (Train/X_train.txt + Test/X_test.txt)",
    )
    fit.add_argument("--train", help="train CSV/Excel, or a UCI folder")
    fit.add_argument("--test", help="test CSV/Excel (not needed for a UCI folder)")
    fit.add_argument("--out", default="outputs", help="folder for predictions and report")
    fit.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a dotted key, repeatable. Example: lvq.alpha=0.15",
    )

    bench = sub.add_parser(
        "bench",
        help="Original (all features) vs Reduced (filtered): accuracy and median timings",
    )
    bench.add_argument("--config", "-c", required=True, help="YAML process file")
    bench.add_argument("--uci", help="UCI folder/zip, overrides data.uci")
    bench.add_argument("--train", help="your own train CSV/Excel")
    bench.add_argument("--test", help="your own test CSV/Excel")
    bench.add_argument("--out", default="outputs/bench", help="folder for bench.yaml and bench.md")
    bench.add_argument("--repeats", type=int, default=7, help="timed passes over the test set")
    bench.add_argument(
        "--check",
        action="store_true",
        help="exit 1 when the result does not match the YAML's `expected` block",
    )
    bench.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")

    xml = sub.add_parser("from-xml", help="read operator parameters from a process XML into YAML")
    xml.add_argument("xml_path", help="process XML file")
    xml.add_argument("-o", "--out", required=True, help="YAML file to write")

    show = sub.add_parser("show-config", help="print the config after YAML + --set")
    show.add_argument("--config", "-c")
    show.add_argument("--set", dest="overrides", action="append", default=[])

    args = parser.parse_args(argv)

    if args.command == "from-xml":
        cfg = config_from_xml(args.xml_path)
        Path(args.out).write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"wrote {args.out}")
        return 0

    cfg = load_config(args.config)
    cfg = apply_set(cfg, args.overrides)

    if args.command == "show-config":
        print(yaml.safe_dump(cfg, sort_keys=False))
        return 0

    data = cfg.get("data") or {}
    if args.uci or args.train or args.test:
        # Data named on the command line replaces everything in the YAML,
        # otherwise data.uci would silently win over the user's own files.
        uci, train, test = args.uci, args.train, args.test
        cfg["data"] = {"uci": uci, "train": train, "test": test}
    else:
        uci, train, test = data.get("uci"), data.get("train"), data.get("test")
    if args.command == "bench" and not args.check and (args.train or args.overrides):
        cfg.pop("expected", None)  # other data or settings: nothing published to compare
    if not uci and not (train and test) and not (train and is_uci_root(train)):
        print(
            "need --uci FOLDER, or data.uci in YAML, or --train/--test files",
            file=sys.stderr,
        )
        return 2

    if uci:
        ensure(uci)

    # One BLAS thread: same summation order and comparable timings everywhere.
    if args.command == "bench":
        with threadpool_limits(1):
            ok = run_bench(cfg, train, test, args.out, uci_root=uci, repeats=args.repeats,
                           title=Path(args.config).stem.upper())
        return 1 if args.check and not ok else 0

    with threadpool_limits(1):
        report = run(cfg, train, test, args.out, uci_root=uci)
    print(json.dumps(report, indent=2))
    print("\n| Model | Accuracy | Correct |\n|---|---:|---:|")
    for name, score in report["learners"].items():
        print(f"| {name.upper()} | {100 * score['accuracy']:.2f}% | {score['correct']}/{score['n']} |")
    print(f"\nwrote {args.out}/report.yaml and predictions.csv")
    return 0
