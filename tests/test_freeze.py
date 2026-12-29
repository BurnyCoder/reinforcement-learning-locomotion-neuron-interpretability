"""Check prospective portability and completeness without creating any Ant test data."""

import json
from pathlib import Path

import pytest

from locomotion.freeze import canonical_json, fingerprint, validate_language
from locomotion.runtime import save_json


def test_git_line_endings_preserve_frozen_checkpoints(tmp_path):
    """Treat LF and CRLF as the same record, but retain all other differences."""
    file = tmp_path / "example.json"
    original = b'{\n  "text": "literal \\r\\n"\n}\n'
    file.write_bytes(original.replace(b"\n", b"\r\n"))
    before = json.loads(file.read_bytes())
    canonical_json(file)
    frozen = fingerprint(file)
    assert file.read_bytes() == original
    assert json.loads(file.read_bytes()) == before
    canonical_json(file)
    assert fingerprint(file) == frozen
    file.write_bytes(original.replace(b"literal", b"changed"))
    assert fingerprint(file) != frozen
    binary = tmp_path / "run.npz"
    binary.write_bytes(b"\r\n")
    with pytest.raises(ValueError):
        canonical_json(binary)
    assert binary.read_bytes() == b"\r\n"


def _language_fixture(path: Path):
    """A deliberately tiny queue with a failed but complete calibration."""
    reader = {"file": "ant-gemma", "batch_pairs": 8}
    writer = {"file": "ant-qwen"}
    inputs = {"targets": 2}
    entries = [{"target": i, "description": "one two three"} for i in range(2)]
    save_json(path / "frozen.json", {"writer": writer, "inputs": inputs, "entries": entries})
    save_json(path / "reader.json", reader)
    save_json(path / "write/model.json", writer)
    save_json(path / "write/inputs.json", inputs)
    save_json(
        path / "calibrate/calibration.json",
        {"summary": {"complete": True, "passed": False, "pairs": 128}, "reader": reader},
    )
    reply = {
        "finish": "stop",
        "text": json.dumps({"rule": "one", "exceptions": "two", "prediction": "three"}),
    }
    for i in range(2):
        save_json(path / f"write/{i:04d}.json", reply)


def test_failed_calibration_kept_and_edited_explanation_detected(tmp_path):
    """Calibration failure affects interpretation, never access to H1 or H3."""
    _language_fixture(tmp_path)
    validate_language(tmp_path, 2)
    save_json(tmp_path / "write/0000.json", {"finish": "length", "text": "{}"})
    with pytest.raises(ValueError, match="description"):
        validate_language(tmp_path, 2)


def test_swapped_ids_and_calibration_reader_rejected(tmp_path):
    """A full length array alone cannot establish that the correct units were frozen."""
    _language_fixture(tmp_path)
    file = tmp_path / "frozen.json"
    record = json.loads(file.read_bytes())
    record["entries"].reverse()
    save_json(file, record)
    with pytest.raises(ValueError, match="order"):
        validate_language(tmp_path, 2)
    _language_fixture(tmp_path)
    save_json(tmp_path / "reader.json", {"file": "different"})
    with pytest.raises(ValueError, match="reader"):
        validate_language(tmp_path, 2)
