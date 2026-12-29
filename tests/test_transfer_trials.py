"""Qualification gates must never be inferred from disk counts alone."""

import numpy as np
import pytest

from locomotion.runtime import save_json
from transfer.trials import aggregate, check_gate, validate_record


def test_gate_requires_correct_complete_previous_record(tmp_path):
    check_gate(tmp_path, "pilot")
    with pytest.raises(FileNotFoundError):
        check_gate(tmp_path, "controls")
    for record in ({"complete": False, "pass": True}, {"complete": True, "pass": False}):
        save_json(tmp_path / "pilot/summary.json", record)
        with pytest.raises(ValueError):
            check_gate(tmp_path, "controls")
    save_json(tmp_path / "pilot/summary.json", {"complete": True, "pass": True})
    check_gate(tmp_path, "controls")
    with pytest.raises(FileNotFoundError):
        check_gate(tmp_path, "test")
    with pytest.raises(ValueError):
        check_gate(tmp_path, "circuit")


def test_qualification_comparison_counts_all_pilot_commands():
    ref = {
        "pass": True,
        "decisions": 4,
        "motors": 12,
        "hidden_values": 20,
        "max_action_error": 1e-8,
        "max_hidden_error": 0,
        "max_raw_error": 0,
        "max_scaled_error": 0,
        "tolerance": 1e-6,
    }
    row = {
        "seed": 56,
        "steps": 4,
        "return": 20,
        "speed": 2,
        "arrived": False,
        "first": None,
        "cap": True,
        "fell": False,
        "reference": ref,
    }
    stats = aggregate([row, {**row, "seed": 78}])
    assert stats["reference"]["decisions"] == 8 and stats["reference"]["motors"] == 24
    assert stats["reference"]["pass"] and stats["first_median"] is None
    with pytest.raises(ValueError):
        aggregate([row, {**row, "steps": 3, "seed": 77}])


def test_wrong_shape_cannot_resume():
    with pytest.raises(ValueError):
        validate_record(
            {"index": 0, "seed": 2, "action": np.zeros((2, 1))},
            "car-ars",
            "discovery",
            0,
            "actor",
            [16],
        )
