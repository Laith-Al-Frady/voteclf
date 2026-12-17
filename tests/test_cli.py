import pytest

from voteclf import cli
from voteclf.config import apply_set


@pytest.fixture
def seen(monkeypatch):
    calls = {}

    def fake(cfg, train, test, out, uci_root=None, **kwargs):
        calls.update(cfg=cfg, train=train, test=test, uci=uci_root)
        return {"learners": {}}

    monkeypatch.setattr(cli, "ensure", lambda uci: calls.update(downloaded=uci))
    monkeypatch.setattr(cli, "run", fake)
    monkeypatch.setattr(cli, "run_bench", fake)
    return calls


@pytest.mark.parametrize("command", ["fit", "bench"])
def test_own_files_replace_uci_in_yaml(seen, command):
    cli.main([command, "-c", "examples/har.yaml", "--train", "a.csv", "--test", "b.csv"])
    assert (seen["train"], seen["test"], seen["uci"]) == ("a.csv", "b.csv", None)
    assert seen["cfg"]["data"]["uci"] is None
    assert "downloaded" not in seen


def test_yaml_data_is_used_by_default(seen):
    cli.main(["bench", "-c", "examples/har.yaml"])
    assert "human+activity" in seen["uci"]
    assert "expected" in seen["cfg"]
    assert seen["downloaded"] == seen["uci"]


def test_one_file_only_is_an_error(seen):
    assert cli.main(["fit", "-c", "examples/har.yaml", "--train", "a.csv"]) == 2


def test_set_null():
    assert apply_set({"data": {"uci": "x"}}, ["data.uci=null"])["data"]["uci"] is None
