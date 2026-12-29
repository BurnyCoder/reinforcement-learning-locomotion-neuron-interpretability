"""Tests for the frozen-field workflow and the shared manuscript table."""

import json

import numpy as np
import pytest

from locomotion.runtime import save_json
from publication.field_report import describe, load_fields
from publication.heldout import Results
from supplement import field_inventory


def test_reject_late_selection_and_modified_raw_text(tmp_path):
    root = tmp_path / "swimmer"
    (root / "test").mkdir(parents=True)
    with pytest.raises(ValueError, match="after opening"):
        field_inventory.freeze(root, tmp_path / "plan", True)
    with pytest.raises(FileNotFoundError):
        field_inventory.freeze(root, tmp_path / "plan", False)
    source = {"rule": "vx", "exceptions": "one", "prediction": "two"}
    save_json(root / "write/0000.json", {"text": json.dumps(source)})
    assert field_inventory.rule_text(root, {"target": 0, "description": "vx one two"}) == "vx"
    with pytest.raises(ValueError):
        field_inventory.rule_text(root, {"target": 0, "description": "vx one THREE"})


def test_inventory_replay_binds_text_and_discovery_before_test(tmp_path, monkeypatch):
    x = np.arange(48, dtype=np.float32).reshape(6, 8)
    y = x[:, :4].copy()
    starts = np.arange(6)
    monkeypatch.setattr(field_inventory, "arrays", lambda *_: (x, y, starts))
    root = tmp_path / "swimmer"
    dest = tmp_path / "results"
    save_json(root / "rules/summary.json", {"widths": [1, 1]})
    records = []
    for i in range(4):
        source = {"rule": "vx", "exceptions": "one", "prediction": "two"}
        save_json(root / f"language/write/{i:04d}.json", {"text": json.dumps(source)})
        records.append({"target": i, "description": "vx one two"})
    x = np.arange(54, dtype=np.float32).reshape(6, 9)
    save_json(
        root / "language/frozen.json",
        {"inputs": {"data_sha256": field_inventory.lm.digest(x, y, starts)}, "entries": records},
    )
    original = field_inventory.freeze(root, dest, True)
    assert original["selected"] == [[3]] * 4
    (root / "test").mkdir()
    assert original == field_inventory.freeze(root, dest, False)
    y[0, 0] = 30
    with pytest.raises(ValueError, match="writer inputs"):
        field_inventory.freeze(root, dest, False)


def test_absent_results_and_per_policy_coverage(tmp_path):
    assert not load_fields(tmp_path)
    score = {
        "named": 4,
        "targets": 8,
        "accuracy": 0.60,
        "shuffled": 0.55,
        "uniform": 0.51,
        "gain": 0.05,
        "ci95": [0.01, 0.08],
    }
    rows = [
        {
            "key": "swimmer",
            "retrospective": False,
            "estimates": {
                "native": score,
                "rotated": score,
                "difference": {"gain": 0.0, "ci95": [-0.02, 0.02]},
            },
        }
    ]
    report = Results()
    describe(report, rows)
    for output in (report.md, report.typ):
        body = " ".join(output)
        assert "Swimmer" in body and "4/8" in body and "60.00%" in body
        assert "Gemma" in body and "rotated" in body.lower()
