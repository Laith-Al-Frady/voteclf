"""Load official UCI HAR / HAPT / HAR-AAL folders (X_*.txt or final_X_*.txt)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd


def is_uci_root(path: str | Path) -> bool:
    try:
        find_uci_root(path)
        return True
    except (FileNotFoundError, ValueError):
        return False


def find_uci_root(path: str | Path) -> Path:
    """Return the folder that contains Train/X_train.txt or train/X_train.txt."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        dest = path.with_suffix("")
        if dest.name.endswith(path.stem):
            dest = path.parent / path.stem
        dest.mkdir(parents=True, exist_ok=True)
        marker = dest / ".voteclf_unzipped"
        if not marker.is_file():
            with zipfile.ZipFile(path) as zf:
                zf.extractall(dest)
            marker.write_text("ok", encoding="utf-8")
        path = dest

    hits = sorted(path.rglob("X_train.txt")) + sorted(path.rglob("final_X_train.txt"))
    if not hits and path.name in {"X_train.txt", "final_X_train.txt"}:
        hits = [path]
    if not hits:
        raise FileNotFoundError(
            f"no X_train.txt or final_X_train.txt under {path}. "
            "Unzip the UCI HAR, HAPT, or HAR-AAL archive here."
        )
    x_file = hits[0]
    folder = x_file.parent
    if folder.name.lower() == "train":
        return folder.parent
    return folder


def load_uci(path: str | Path, label: str = "Class") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build train/test tables from a UCI HAR, HAPT, or HAR-AAL download."""
    root = find_uci_root(path)
    train_dir, test_dir = _split_dirs(root)
    names = _feature_names(root)
    train = _read_split(train_dir, "train", names, label)
    test = _read_split(test_dir, "test", names, label)
    return train, test


def _split_dirs(root: Path) -> tuple[Path, Path]:
    for train_name, test_name in (("Train", "Test"), ("train", "test")):
        if (root / train_name / "X_train.txt").is_file():
            test_dir = root / test_name
            if not (test_dir / "X_test.txt").is_file():
                raise FileNotFoundError(test_dir / "X_test.txt")
            return root / train_name, test_dir
    if (root / "X_train.txt").is_file() and (root / "X_test.txt").is_file():
        return root, root
    if (root / "final_X_train.txt").is_file() and (root / "final_X_test.txt").is_file():
        return root, root
    raise FileNotFoundError(f"cannot find Train/X_train.txt or final_X_train.txt under {root}")


def _feature_names(root: Path) -> list[str]:
    feat = root / "features.txt"
    if not feat.is_file():
        return []
    names: list[str] = []
    seen: dict[str, int] = {}
    for raw in feat.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        name = parts[1].strip() if len(parts) == 2 and parts[0].isdigit() else line
        name = name.replace(" ", "_")
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        names.append(name)
    return names


def _read_split(folder: Path, split: str, names: list[str], label: str) -> pd.DataFrame:
    x_path = y_path = None
    for prefix in ("", "final_"):
        cand_x = folder / f"{prefix}X_{split}.txt"
        cand_y = folder / f"{prefix}y_{split}.txt"
        if cand_x.is_file() and cand_y.is_file():
            x_path, y_path = cand_x, cand_y
            break
    if x_path is None or y_path is None:
        raise FileNotFoundError(f"need X_{split}.txt and y_{split}.txt (or final_*) in {folder}")
    x = pd.read_csv(x_path, sep=_detect_sep(x_path), header=None, engine="python")
    y = pd.read_csv(y_path, sep=r"\s+", header=None, engine="python").iloc[:, 0].astype(int)
    if names and len(names) == x.shape[1]:
        x.columns = names
    else:
        x.columns = [f"V{i}" for i in range(1, x.shape[1] + 1)]
    frame = x.copy()
    frame[label] = y.to_numpy()
    return frame


def _detect_sep(path: Path) -> str:
    with path.open(encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
    if first.count(",") >= 2:
        return ","
    return r"\s+"
