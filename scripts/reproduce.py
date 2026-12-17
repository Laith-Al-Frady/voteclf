"""Reproduce the published HAR and HAPT results with one command.

Downloads the data from UCI when needed, trains everything, then prints the
accuracy of every model and the results table next to the published one.
Exit code 1 when a feature count or a vote count does not match.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from voteclf.bench import results_tables

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("har", "hapt")


def main() -> int:
    # All downloads first, so a network problem shows before any training.
    if subprocess.run([sys.executable, "scripts/fetch_uci.py", *DATASETS], cwd=ROOT).returncode:
        return 1
    for name in DATASETS:
        print(f"\n===== {name.upper()} =====", flush=True)
        (ROOT / f"outputs/bench_{name}/bench.yaml").unlink(missing_ok=True)
        command = [
            sys.executable, "-m", "voteclf", "bench", "--check",
            "-c", f"examples/{name}.yaml", "--out", f"outputs/bench_{name}", *sys.argv[1:],
        ]
        code = subprocess.run(command, cwd=ROOT).returncode
        if not (ROOT / f"outputs/bench_{name}/bench.yaml").is_file():
            print(f"\n{name.upper()} did not finish, see the error above.")
            return code or 1

    reports = {
        name.upper(): yaml.safe_load((ROOT / f"outputs/bench_{name}/bench.yaml").read_text(encoding="utf-8"))
        for name in DATASETS
    }
    tables = results_tables(reports)
    checks = [f"{title} {line}" for title, report in reports.items() for line in report["check"]]
    failed = any("MISMATCH" in line for line in checks)
    verdict = (
        "Some results do NOT match the published table."
        if failed
        else "All results match the published table."
        if all("EXACT" in line for line in checks)
        else "All results match the published table within the allowed 2 test rows."
    )
    (ROOT / "outputs/RESULTS.md").write_text(
        tables + "\n" + "\n".join(f"- {line}" for line in checks) + f"\n\n{verdict}\n", encoding="utf-8"
    )
    print("\n" + "=" * 30 + " FINAL RESULTS " + "=" * 30 + "\n")
    print(tables)
    print("\n".join(checks))
    print("\nTimes depend on the processor, so they are shown but not checked.")
    print("Saved in outputs/RESULTS.md")
    print(f"\n{verdict}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
