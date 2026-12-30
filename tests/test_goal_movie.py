"""Check both manipulations and the visual clock against the registered body."""

import json
from pathlib import Path

import numpy as np
import pytest

from publication.goal_movie import plan, sequence


def test_freeze_and_half_speed():
    order = sequence()
    assert len(order) == 120
    assert order[:20] == [0] * 20
    assert order[-20:] == [40] * 20
    np.testing.assert_array_equal(order[20:-20], np.arange(40).repeat(2))


def test_every_history_and_dose_uses_the_median_body():
    summary = Path("results/foot-goal/summary.json")
    if not summary.exists():
        pytest.skip("Optional matched study absent")
    data = json.loads(summary.read_bytes())
    parts = plan(Path("results"))
    assert [(p["warm"], p["dose"]) for p in parts] == [(0, 1), (1, 1), (0, 2), (1, 2)]
    assert all(p["body"] == data["example"] for p in parts)
    with np.load(summary.parent / f"bodies/{data['example']:03d}.npz") as f:
        y = f["motion"][..., 1]
        for p in parts:
            real = y[p["warm"]]
            np.testing.assert_allclose(p["means"], real[:, [0, p["dose"] + 1]])
            assert p["frames"] == len(sequence()) and p["fps"] == 20
