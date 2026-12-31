"""Counterexamples to invalid causal interpretations, using no policy or simulator."""

import runpy
from pathlib import Path

import numpy as np
import pytest

audit = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "verify_causal_claims.py"))


def test_positive_projection_can_increase_donor_distance():
    """A positive parallel component can coexist with a larger perpendicular error."""
    action = np.array([[[0.0, 0.0], [0.1, 0.8]], [[0.5, 0.0], [0.5, 0.0]]])
    projected, farther = audit["command_changes"](action)
    np.testing.assert_allclose(projected, [[0, 0.1], [0, 0]])
    assert farther.tolist() == [[False, True], [False, False]]
    action[1, 0] = action[0, 0]
    np.testing.assert_array_equal(audit["command_changes"](action)[0], 0)


def test_identical_observed_success_is_not_a_guarantee():
    """No observed losses still permit a nonzero population loss probability."""
    assert audit["success_limit"](np.zeros(256)) == pytest.approx(0.025 ** (1 / 256) - 1)


def test_time_limit_differs_from_early_stop_and_arrival():
    """Same tape can be a valid timeout or a truncated record given a different cap."""
    replay = audit["car_replay"]
    assert replay(-0.5, 0, np.zeros(2), 2) == (0, 0.0)
    with pytest.raises(ValueError, match="stopped early"):
        replay(-0.5, 0, np.zeros(2), 3)
    assert replay(0.449, 0.03, np.ones(1), 2) == (1, 99.9)
    with pytest.raises(ValueError, match="passed an arrival"):
        replay(0.449, 0.03, np.ones(2), 2)


def test_zero_sham_cannot_pass_and_changed_summary_fails():
    """The check should fail closed on a discrepancy in a reported bound."""
    sample = np.zeros(20)
    record = {"mean": 0, "ci": [0, 0], "lower": 0}
    assert audit["compare"](sample, record, [3], 16)["lower"] == 0
    with pytest.raises(AssertionError):
        audit["compare"](sample, {**record, "lower": 0.02}, [3], 16)
