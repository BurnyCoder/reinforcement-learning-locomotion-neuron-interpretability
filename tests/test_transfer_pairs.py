"""Check donor choice before observing any action or hidden label."""

import numpy as np
import pytest

from transfer.matching import candidates, pairs, projection, ranked_peers


def test_car_prioritizes_position_and_keeps_misses():
    x = np.zeros((20, 2))
    x[[0, 2, 6, 8]] = [[0.4, 0.01], [0.3, 0.02], [0.41, -0.02], [0.305, -0.03]]
    match = pairs("car-ars", x, np.ones(2))
    assert match["steps"] == [2, 8]
    assert match["distance"] == pytest.approx(0.005)
    x[:, 1] = abs(x[:, 1])
    assert pairs("car-ppo", x, np.ones(2)) is None
    assert pairs("car-ppo", x[:7], np.ones(2)) is None


def test_point_matches_radius_and_distinct_radial_speeds():
    x = np.zeros((22, 4))
    x[[4, 12]] = [[0.18, 0, 0.03, 0], [0, 0.18, 0, -0.04]]
    assert pairs("pointmass", x, np.ones(4))["steps"] == [4, 12]
    x[12, 3] = 0.03
    assert pairs("pointmass", x, np.ones(4)) is None


@pytest.mark.parametrize("key,width,field", [("hopper", 11, 6), ("swimmer", 9, 7), ("walker", 24, 8)])
def test_gait_matches_specific_fields(key, width, field):
    x = np.zeros((15, width))
    x[0, field] = 1
    x[8, field] = -1 if key != "walker" else 0
    if key == "walker":
        x[0, field] = 0
        x[8, field] = 1
    assert pairs(key, x, np.ones(width))["steps"] == [0, 8]
    x[8, 0] = 4.0
    assert pairs(key, x, np.ones(width)) is None
    assert pairs(key, x, np.ones(width) * 10)["steps"] == [0, 8]


def test_walker_excludes_late_contacts():
    x = np.zeros((200, 24))
    x[100:, 13] = 1
    assert pairs("walker", x, np.ones(24)) is None


def test_projection_and_stable_discovery_choice():
    a, b = np.array([0.0, 0.0]), np.array([0.3, 0.4])
    np.testing.assert_allclose(projection(a, b, np.stack([a, b, -b])), [0, 0.5, -0.5])
    assert projection(a, a, b) == 0
    assert candidates(np.array([1.0, 1.0, -5.0, 0.0]), [2, 2]) == [
        {"layer": 0, "unit": 0, "projection": 1.0}
    ]
    assert ranked_peers(np.ones(12), np.zeros(12))[2] == [0, 1, 3, 4, 5, 6, 7, 8]
