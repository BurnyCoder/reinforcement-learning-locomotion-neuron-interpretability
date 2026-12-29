"""An overlapping reader can block replacement on Windows, even with delete sharing."""

from threading import Timer

import pytest

from publication.status_read import latest, publish_status


def test_atomic_replace_after_reader_releases_file(tmp_path):
    p = tmp_path / "status.json"
    with pytest.raises(OSError):
        latest(p)
    p.write_text('{"done":0}', encoding="utf-8")
    with p.open(encoding="utf-8") as original:
        release = Timer(0.11, original.close)
        release.start()
        try:
            publish_status(p, {"done": 1})
        finally:
            release.join()
    assert latest(p) == {"done": 1}


def test_only_status_can_be_retried(tmp_path):
    calls = []

    def fail(path, data):
        calls.append(path)
        raise PermissionError("test")

    with pytest.raises(PermissionError):
        publish_status(tmp_path / "summary.json", {}, save=fail)
    assert len(calls) == 1
    with pytest.raises(PermissionError):
        publish_status(tmp_path / "status.json", {}, save=fail, pause=lambda dt: None)
    assert 2 < len(calls) < 12
