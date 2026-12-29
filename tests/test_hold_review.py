"""Reject time shifts, hidden failures or dropped rows when reconstructing the visual comparisons."""

import numpy as np
import pytest

from publication.hold_review import audit_trace, interval


def test_recheck_the_last_pose_and_unhealthy_step():
    q = np.zeros((4, 29))
    q[:, 0] = np.arange(4)
    q[:, 2] = 0.5
    q[:, 3] = 1
    row = {
        "full0_state": q,
        "full0_healthy": np.ones(3, bool),
        "goal": np.array([3, 0]),
        "axis": np.array([1.0, 0.0]),
        "pose": np.array([[0, 0, -3]]),
        "end": q[-1:, :3].copy(),
        "stable": np.array([True]),
        "arrival": np.array([True]),
        "steps": np.array([3]),
        "full0_hit": True,
    }
    audit_trace(row, "full0", 0)
    row["full0_healthy"][2] = False
    with pytest.raises(AssertionError):
        audit_trace(row, "full0", 0)
    row["full0_healthy"][2] = True
    row["full0_state"][-1, 0] = 4
    with pytest.raises(AssertionError):
        audit_trace(row, "full0", 0)


def test_paired_resampling_counts():
    y = np.array([-2.0, 4.0, 7.0])
    repeats = np.array([[0, 3, 0], [1, 1, 1], [2, 1, 0]])
    a = interval(y, repeats)
    np.testing.assert_allclose(a, [3, *np.quantile([4.0, 3.0, 0.0], [0.025, 0.975, 0.05 / 9])])
