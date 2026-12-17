import pytest
from pathlib import Path

from voteclf.config import apply_set, load_config
from voteclf.engine import run


def test_demo_fit(tmp_path):
    pytest.importorskip("h2o")
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "examples" / "demo.yaml")
    cfg = apply_set(cfg, ["lvq.neurons=9"])
    report = run(
        cfg,
        root / "examples" / "demo_train.csv",
        root / "examples" / "demo_test.csv",
        tmp_path,
    )
    assert report["glm_backend"] == "h2o"
    assert report["n_classes"] == 3
    assert report["learners"]["vote"]["n"] == 30
    assert (tmp_path / "predictions.csv").exists()
