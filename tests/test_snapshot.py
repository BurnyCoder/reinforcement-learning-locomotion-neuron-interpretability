"""A signed-off test manifest must bind the archived bytes before any test."""

from pathlib import Path

import pytest

from locomotion.freeze import fingerprint
from locomotion.runtime import save_json
from publication.snapshot import verify_contents


def test_replay_checks_all_manifest_entries_and_reports_raw_counts(tmp_path):
    record = tmp_path / "src/locomotion/sample.py"
    record.parent.mkdir(parents=True)
    record.write_bytes(b"sample = 0\n")
    root = tmp_path / "results/ant-sb3"
    save_json(root / "language/write/0000.json", {"text": "a"})
    save_json(root / "language/calibrate/0/absent/00.json", {"text": "b"})
    save_json(root / "freeze.json", {"sha256": {"src/locomotion/sample.py": fingerprint(record)}})
    result = verify_contents(tmp_path)
    assert (
        result["inputs"] == 1 and result["writer_records"] == 1 and result["calibration_requests"] == 1
    )
    record.write_bytes(b"sample = 1\n")
    with pytest.raises(ValueError):
        verify_contents(tmp_path)


def test_no_manifest_before_protocol_lock(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_contents(Path(tmp_path))
