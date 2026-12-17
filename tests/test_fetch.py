import io
import zipfile

import pytest

from voteclf import fetch


def _zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.txt", "data")
    return buffer.getvalue()


def test_download_retries_after_dropped_connection(monkeypatch, tmp_path):
    answers = [ConnectionResetError("dropped"), io.BytesIO(_zip()[:20]), io.BytesIO(_zip())]

    def urlopen(url, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    fetch.download("http://x", tmp_path / "x.zip")
    assert zipfile.is_zipfile(tmp_path / "x.zip")
    assert not answers


def test_download_gives_up_with_a_clear_message(monkeypatch, tmp_path):
    def urlopen(url, timeout):
        raise ConnectionResetError("dropped")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="Could not download"):
        fetch.download("http://x", tmp_path / "x.zip")
