"""Falsification cases for the independent reconstruction of PointMass movement."""

import copy

import numpy as np
import pytest

from publication.point_audit import derive_selection, verify_estimates, verify_record
from supplement.point_design import plan, unit_stats
from supplement.point_stats import summarize


def test_independent_selection_excludes_stronger_parallel_and_constant_units():
    """The middle unit goes the same way. A constant unit cannot win despite a huge shift."""
    x = np.vstack([np.zeros(500), np.arange(500) + 1.0, np.zeros(500)])
    x[:, 499] = 0
    shifts = np.zeros((16, 500, 2))
    shifts[:, 0, 0] = 4
    shifts[:, 1, 0] = 3
    shifts[:, 300, 1] = -2
    shifts[:, 499, 0] = -9
    selected = derive_selection(x, shifts)
    assert [s["index"] for s in selected] == [0, 300]
    assert selected[1]["peers"] == list(range(301, 309))
    assert selected == plan(shifts, unit_stats(x))


def test_wrong_bounds_wrong_geometry_and_swapped_controls_fail():
    """Give each comparator a distinct shift so that its label can be checked."""
    paths = np.zeros((128, 35, 201, 4))
    rng = np.random.default_rng(42)
    paths[:, 1, 80, 0] = rng.normal(0.16, 0.01, 128)
    paths[:, 18, 80, 1] = rng.normal(-0.11, 0.02, 128)
    paths[:, 2:10, 80, 0] = 0.08
    paths[:, 10:18, 80, 0] = 0.01
    paths[:, 19:27, 80, 1] = -0.03
    outside = np.zeros((128, 35, 80), bool)
    errors = np.zeros((128, 35))
    chosen = [{"direction": [1, 0]}, {"direction": [0, -1]}]
    result = summarize(paths, outside, errors, chosen)
    verify_estimates(paths, outside, errors, chosen, result)
    bad = copy.deepcopy(result)
    bad["tests"][1], bad["tests"][2] = bad["tests"][2], bad["tests"][1]
    with pytest.raises(AssertionError):
        verify_estimates(paths, outside, errors, chosen, bad)
    for field in ("lower", "mean"):
        bad = copy.deepcopy(result)
        bad["tests"][-1][field] += 0.001
        with pytest.raises(AssertionError):
            verify_estimates(paths, outside, errors, chosen, bad)
    paths[0, 18, 80, 1] *= -1
    with pytest.raises(AssertionError):
        verify_estimates(paths, outside, errors, chosen, result)


def test_tape_must_be_signed_and_branch_must_share_initial_state():
    """A sign flip leaves the Euclidean length identical but breaks the intended comparison."""
    selected = [
        {"index": 0, "peers": list(range(1, 9))},
        {"index": 301, "peers": list(range(302, 310))},
    ]
    ids = [-1, 0, *range(1, 9), *([0] * 8), 301, *range(302, 310), *([301] * 8)]
    row = {
        "index": 2,
        "seed": 3,
        "binding": "bound",
        "ids": np.array(ids),
        "prefix": np.zeros((251, 4)),
        "original": np.zeros((250, 2), np.float32),
        "state": np.zeros((35, 201, 4)),
        "action": np.zeros((35, 200, 2), np.float32),
        "outside": np.zeros((35, 80), bool),
        "dose": np.zeros((35, 80)),
        "norm_error": np.zeros(35),
    }
    row["dose"][[1, *range(10, 18)], 0] = -0.18
    verify_record(row, "replicate", 2, 3, "bound", selected)
    row["dose"][17, 0] = 0.18
    with pytest.raises(AssertionError):
        verify_record(row, "replicate", 2, 3, "bound", selected)
    row["dose"][17, 0] = -0.18
    row["state"][34, 0, 1] = 0.01
    with pytest.raises(AssertionError):
        verify_record(row, "replicate", 2, 3, "bound", selected)


def test_point_release_waits_for_audit_and_rejects_stale_data(tmp_path):
    """No effect appears in the paper before a matching independent verification."""
    import json
    from hashlib import sha256

    from publication.point_report import load_point

    (tmp_path / "pilot").mkdir()
    trial = tmp_path / "pilot/000.npz"
    trial.write_bytes(b"first")
    src = tmp_path / "pilot/summary.json"
    src.write_text(
        json.dumps(
            {
                "complete": True,
                "phase": "pilot",
                "hashes": {"000.npz": sha256(trial.read_bytes()).hexdigest()},
            }
        )
    )
    assert load_point(tmp_path) == {}
    (tmp_path / "audit").mkdir()
    record = tmp_path / "audit/pilot.json"
    record.write_text(
        json.dumps({"verified": True, "phase": "pilot", "source": sha256(src.read_bytes()).hexdigest()})
    )
    assert "pilot" in load_point(tmp_path)
    trial.write_bytes(b"later")
    with pytest.raises(ValueError):
        load_point(tmp_path)
