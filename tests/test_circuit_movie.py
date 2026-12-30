"""Choose a demonstrative circuit suffix without filtering by success, sign or duration."""

import numpy as np
import pytest

from publication.circuit_movie import choose, frame_data, visits


def row(i, a, b):
    return {
        "index": i,
        "matched": {"steps": [3, 8]} if a else None,
        "arms": {"original": {"delay": a}, "small": {"delay": b}},
    }


def test_median_preserves_both_visits_in_stable_start_order():
    trials = [row(0, [], []), row(1, [2, 3], [1, 8]), row(2, [4, 5], [9, 0])]
    items = visits(trials, "small")
    assert [v["difference"] for v in items] == [-1, 5, 5, -5]
    assert choose(items) == items[0]
    assert choose(items[1:]) == items[1]
    with pytest.raises(ValueError):
        visits([row(0, [1], [2, 3])], "small")


def test_a_miss_is_not_an_arrival_and_terminal_frame_has_no_motor_value():
    states = np.array([[0.4, 0.01], [0.42, 0.02], [0.44, 0.02]])
    p = {"states": states, "commands": np.array([0.25, 0.125]), "hit": False}
    assert frame_data(p, 0) == (0.4, 0.01, 0.25, None)
    assert frame_data(p, 3) == (0.44, 0.02, None, "Time limit")
    assert frame_data({**p, "hit": True}, 2)[-1] == "Arrived"
