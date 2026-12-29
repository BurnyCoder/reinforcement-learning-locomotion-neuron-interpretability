"""Check that the explorer shows the requested arm, after the correct first exit."""

import numpy as np
import pytest

from publication.steering_display import control_plot, series


def test_read_index_uses_long_arm_order_and_early_hit():
    names = np.array(["original", "sham", "swap", "random", "random"])
    row = {
        "arm": names,
        "unit": np.array([-1, -1, 8, 8, 8]),
        "layer": np.array([-1, 0, 0, 0, 0]),
        "draw": np.array([0, 0, 0, 0, 1]),
        "horizon": np.array([1000, 5, 1000, 1000, 1000]),
        "steps": np.array([[2, 2, 2, 2, 2], [2, 2, 2, 2, 2]]),
        "hit": np.ones((2, 5), bool),
        "d5": np.zeros((2, 5)),
        "d25": np.zeros((2, 5)),
        "action": np.ones((2, 5, 8)),
    }
    long = np.zeros((2, 4, 1001, 2))
    long[1, 3, 1:, 1] = 5
    row["long_xy"] = long
    row["xy"] = np.zeros((2, 5, 6, 2))
    row["xy"][:, [0, 2, 3, 4]] = long[:, :, :6]
    line = series(row, 1, "random", 0, 8, 1)
    assert line["xy"] == [[0, 0], [0, 5], [0, 5]] and line["hit"]
    with pytest.raises(ValueError):
        series(row, 1, "random", 0, 8, 2)


def test_control_figure_uses_all_candidates_and_preserves_signs():
    sample = {"mean": -0.0006, "ci95": [-0.002, 0.001], "lower": -0.004}
    item = {
        "unit": 8,
        "layer": 3,
        "contrasts": {k: sample for k in ("d5", "over_peers", "over_random")},
    }
    svg = control_plot([item])
    assert svg.count("data-point=") == 3 and "-0.00060" in svg
