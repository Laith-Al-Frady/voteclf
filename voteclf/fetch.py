"""Download the official UCI HAR and HAPT archives when they are missing.

Every file the pipeline reads is checked against a SHA-256, so two machines
cannot silently train on different data. Valid data is never downloaded twice.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

DEST = Path("data/uci-data")
ATTEMPTS = 6
BASE = "https://archive.ics.uci.edu/static/public"

DATASETS = {
    "har": {
        "url": f"{BASE}/240/human+activity+recognition+using+smartphones.zip",
        "folder": "human+activity+recognition+using+smartphones",
        "files": {
            "UCI HAR Dataset/features.txt": "b384889885b1c8680ecf250e0e605b4c79536cdf09ce9f2fa7225a3c6773b5c7",
            "UCI HAR Dataset/train/X_train.txt": "9c1246099c8d5463779eec5a3845cc3898df9d8c715441ab2a1232d4421fc42f",
            "UCI HAR Dataset/train/y_train.txt": "415b3357e2e2d5e70a45c781947c6bdd80e0410a579d862eedcd6bbce3c694ef",
            "UCI HAR Dataset/test/X_test.txt": "99035209add50d17650e847d8a4658d784a5707466ebb7c2deb97c28e5250a78",
            "UCI HAR Dataset/test/y_test.txt": "2a94cb53ca46b956c1b2aebd4a09a72badd8a8e9ea9cdfe9f31b3306a08666bb",
        },
    },
    "hapt": {
        "url": f"{BASE}/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
        "folder": "smartphone+based+recognition+of+human+activities+and+postural+transitions",
        "files": {
            "features.txt": "bd297980ae769f576fe3b796936b17542e8825df967d6f475ac6214b31bc2fc5",
            "Train/X_train.txt": "f1a592003951d20aa10000c46896e1f3e43ae010a5dbc5a055032f74706e21be",
            "Train/y_train.txt": "d7b324ab77967687c49bf8d894e6ea440896bb50642ad4ab5ab9323731170dc0",
            "Test/X_test.txt": "25df402f6619099aaad8e16cee2b883e294bd1997461876784dc66fb93f68970",
            "Test/y_test.txt": "7057de0aef56be9d94ed86b6ae805f62fe8fa99c10e5135b6292fa54cf97ea3b",
        },
    },
}


def bad_files(root: Path, files: dict[str, str]) -> list[str]:
    return [
        name
        for name, want in files.items()
        if not (root / name).is_file()
        or hashlib.sha256((root / name).read_bytes()).hexdigest() != want
    ]


def download(url: str, path: Path) -> None:
    """Save ``url``; start again when the connection drops or the zip is cut short."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if zipfile.is_zipfile(path):
                return
            reason = "incomplete file"
        except (OSError, http.client.HTTPException) as error:
            reason = str(error) or type(error).__name__
        print(f"  attempt {attempt} of {ATTEMPTS} failed: {reason}", flush=True)
        if attempt < ATTEMPTS:
            time.sleep(5 * attempt)
    raise SystemExit(
        "Could not download from UCI. Check the internet connection and run the same command again,\n"
        f"or download {url} in a browser and unzip it as described in data/README.md"
    )


def extract(archive: zipfile.ZipFile, root: Path, files: dict[str, str]) -> None:
    """Write the needed members only. HAR keeps its data in a zip inside the zip."""
    for member in archive.namelist():
        if member in files:
            target = root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        elif member.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(archive.read(member))) as inner:
                extract(inner, root, files)


def ensure(path: str | Path) -> None:
    """Download the dataset that belongs at ``path``; do nothing for other paths."""
    path = Path(path)
    for name, spec in DATASETS.items():
        if path.name == spec["folder"]:
            fetch(name, path)


def fetch(name: str, root: Path | None = None) -> None:
    spec = DATASETS[name]
    root = root or DEST / spec["folder"]
    if not bad_files(root, spec["files"]):
        print(f"{name}: already present and verified")
        return
    print(f"{name}: downloading {spec['url']} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "uci.zip"
        download(spec["url"], path)
        with zipfile.ZipFile(path) as archive:
            extract(archive, root, spec["files"])
    bad = bad_files(root, spec["files"])
    if bad:
        raise SystemExit(f"{name}: missing or wrong checksum after download: {bad}")
    print(f"{name}: verified in {root}")


def main(names: list[str]) -> None:
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset {unknown}, use: {', '.join(DATASETS)}")
    for name in names or DATASETS:
        fetch(name)

