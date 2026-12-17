"""Copy H2O 3.42.0.1's h2o.jar into lib/h2o.jar.

Tries, in order:
1. the jar that shipped with the installed ``h2o`` pip package
2. the official H2O 3.42.0.1 zip from S3
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "lib" / "h2o.jar"
VERSION = "3.42.0.1"
ZIP_URL = "https://h2o-release.s3.amazonaws.com/h2o/rel-zurich/1/h2o-3.42.0.1.zip"


def _from_pip() -> Path | None:
    try:
        import h2o.backend.server as server
    except ImportError:
        return None
    backend_dir = Path(server.__file__).resolve().parent
    jar = backend_dir / "bin" / "h2o.jar"
    return jar if jar.is_file() else None


def _from_zip() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {ZIP_URL} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "h2o.zip"
        urllib.request.urlretrieve(ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if n.endswith("/h2o.jar") or n == "h2o.jar"]
            if not names:
                raise FileNotFoundError("zip did not contain h2o.jar")
            member = names[0]
            zf.extract(member, tmp)
            shutil.copyfile(Path(tmp) / member, DEST)
    print(f"wrote {DEST} ({DEST.stat().st_size} bytes)")


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.is_file() and DEST.stat().st_size > 1_000_000:
        print(f"already present: {DEST} ({DEST.stat().st_size} bytes)")
        return 0
    pip_jar = _from_pip()
    if pip_jar is not None:
        shutil.copyfile(pip_jar, DEST)
        print(f"copied from pip package: {DEST} ({DEST.stat().st_size} bytes)")
        return 0
    _from_zip()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
