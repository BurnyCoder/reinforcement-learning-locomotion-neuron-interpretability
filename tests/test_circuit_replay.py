"""Tie the interactive four-car viewer to physical outcomes and release metadata."""

import numpy as np
import pytest

from publication.circuit_replay import pack, summary


def test_last_pose_is_not_an_extra_action():
    t = {
        "states": np.array([[0.25, 0.1], [0.5, 0.15]], np.float32),
        "commands": np.array([0.7], np.float32),
        "hit": True,
    }
    data = pack(t)
    np.testing.assert_array_equal(
        np.frombuffer(data, "<f4"), np.array([0.25, 0.1, 0.7, 0.5, 0.15], np.float32)
    )
    with pytest.raises(ValueError):
        pack({**t, "states": t["states"].astype(float) + 1.0e-11})


def test_display_outcomes_require_all_directions():
    a = {"start": 2, "visit": 0, "original": 15, "new": 24, "difference": 9}
    b = {"start": 2, "visit": 1, "original": 3, "new": -1, "difference": -4}
    d = summary([a, b])
    assert d["mean"] == 2.5 and d["visits"] == 2
    assert d["positive"] == 1 and d["negative"] == 1
    with pytest.raises(ValueError):
        summary([a])
