"""Load train/test from CSV, Excel, or an official UCI HAR/HAPT folder."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from voteclf.uci import is_uci_root, load_uci


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir() or path.suffix.lower() == ".zip":
        raise ValueError(f"{path} looks like a UCI folder; use load_split() / data.uci")
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"unsupported table type: {path.suffix}")


def load_split(
    train_path: str | Path | None,
    test_path: str | Path | None,
    uci_root: str | Path | None = None,
    label: str = "Class",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test).

    Official UCI zip/folder (HAR or HAPT) can be passed as ``uci_root``,
    or as ``train_path`` when that path contains X_train.txt.
    """
    if uci_root:
        return load_uci(uci_root, label=label)

    if train_path and is_uci_root(train_path):
        if test_path and Path(test_path).resolve() != Path(train_path).resolve() and Path(test_path).is_file():
            raise ValueError(
                "data.uci / a UCI folder already has Train and Test. "
                "Do not also pass a separate test file."
            )
        return load_uci(train_path, label=label)

    if not train_path or not test_path:
        raise ValueError("need data.uci, or both data.train and data.test")
    return load_table(train_path), load_table(test_path)
