"""Numerical and sampling contracts for the CPU replay, without loading checkpoints."""

import numpy as np
import pytest

from scripts.cpu_release_replay import compare, selected


def test_compare_no_broadcasting_or_missing_data():
    for bad in ([np.nan], [np.inf], [], [[1]]):
        with pytest.raises(ValueError):
            compare({}, "action", [1], bad)


def test_compare_uses_absolute_error_and_retains_worst():
    values = {}
    compare(values, "raw", [10000.0], [10000.01])
    compare(values, "raw", [1], [1])
    assert values["raw"] == pytest.approx(0.01)


def test_swap_selection_uses_indices_and_horizon_only():
    names = ["original", "sham", "whole"] + ["swap"] * 8 + ["random"]
    record = {
        "arm": np.array(names),
        "layer": [-1] + [0] * 11,
        "unit": [-1] * 3 + list(range(8)) + [0],
        "long": [True, False, False, False, True] + [False] * 6 + [True],
    }
    assert list(selected(record, [8])) == [0, 1, 2, 3, 4, 7, 10]
    record["horizon"] = np.where(record.pop("long"), 1000, 5)
    assert list(selected(record, [8])) == [0, 1, 2, 3, 4, 7, 10]
    record["arm"][1] = "random"
    with pytest.raises(ValueError):
        list(selected(record, [8]))
