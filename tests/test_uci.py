from pathlib import Path

import pytest

from voteclf.uci import find_uci_root, load_uci

HAPT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "uci-data"
    / "smartphone+based+recognition+of+human+activities+and+postural+transitions"
)


@pytest.mark.skipif(not (HAPT / "Train" / "X_train.txt").is_file(), reason="UCI HAPT not downloaded")
def test_load_uci_hapt():
    root = find_uci_root(HAPT)
    train, test = load_uci(root)
    assert train.shape[0] == 7767
    assert test.shape[0] == 3162
    assert "Class" in train.columns
    assert train.shape[1] == 562
    assert set(train["Class"].unique()) <= set(range(1, 13))
