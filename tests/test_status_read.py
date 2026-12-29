"""Status observers must leave the active writer free to atomically replace its file."""

import json

import pytest

from publication.status_read import latest, open_shared


def test_atomic_replace_keeps_old_reader_working(tmp_path):
    p = tmp_path / "status.json"
    with pytest.raises(OSError):
        latest(p)
    p.write_text('{"done":0}', encoding="utf-8")
    new = tmp_path / "next.tmp"
    new.write_text('{"done":1}', encoding="utf-8")
    with open_shared(p) as original:
        new.replace(p)
        assert json.load(original) == {"done": 0}
        assert latest(p) == {"done": 1}
