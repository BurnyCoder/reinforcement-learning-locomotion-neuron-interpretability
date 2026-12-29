"""Frozen transfer inputs must be portable and must precede all held-out data."""

import pytest

from locomotion.runtime import save_json
from transfer.lock import create, files_hash, streams, verify


def test_transfer_streams_separate():
    a, b = streams("car-ars"), streams("car-ppo")
    combined = [i for v in (a, b) for row in v.values() for g in row for i in g]
    assert len(combined) == len(set(combined))
    assert len(a["discovery"]) == 256 and len(a["circuit"]) == 256


def test_check_changed_input_and_no_past_lock(tmp_path):
    root = tmp_path / "car-ars"
    p = root / "language/frozen.json"
    save_json(p, {"a": "text"})
    old = files_hash([p])
    p.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    assert old == files_hash([p])
    with pytest.raises(FileNotFoundError):
        verify(root)
    (root / "test").mkdir()
    with pytest.raises(ValueError, match="predate"):
        create(root)
    save_json(p, {"a": "other"})
    assert old != files_hash([p])
