"""Check the signed body measurements independently of the transfer runner."""

import numpy as np
import pytest

from publication.motion_readout import early_changes, rows


def example(width, obs_width):
    """Two directions, one original and one edit. The second edit ends early."""
    path = np.zeros((2, 2, 6, width))
    early = np.zeros((2, 2, 5, obs_width))
    path[0, 1, -1, 0] = 5
    path[1, 1, 2:, 0] = -2
    return {
        "trajectory": path,
        "early": early,
        "steps": np.array([[80, 20], [10, 2]]),
        "dt": 0.5,
        "arm": np.array(["original", "swap"]),
        "layer": np.array([-1, 0]),
        "unit": np.array([-1, 0]),
    }


def test_swimmer_difference_and_stopped_time():
    r = example(10, 9)
    # The internal angles are state indices 3 and 4. The velocities begin at 5.
    r["trajectory"][0, 1, -1, [3, 4, 8, 9]] = [0.6, 0.2, 0.5, -1.0]
    r["early"][0, 1, -1, [1, 2, 6, 7]] = [0.6, 0.2, 0.5, -1.0]
    x = early_changes("swimmer", r)
    np.testing.assert_allclose(x["speed5"][:, 1], [2.0, -2.0])
    np.testing.assert_allclose(x["joint_difference"][:, 1], [0.4, 0.0])
    np.testing.assert_allclose(x["relative_rate"][:, 1], [1.5, 0.0])
    r["early"][0, 1, -1, 2] = -0.2
    with pytest.raises(AssertionError):
        early_changes("swimmer", r)


def test_hopper_respects_sensor_clipping():
    r = example(12, 11)
    r["trajectory"][0, 1, -1, [1, 2, 7]] = [1.3, -0.5, 12.0]
    r["early"][0, 1, -1, [0, 1, 6]] = [1.3, -0.5, 10.0]
    x = early_changes("hopper", r)
    assert x["vertical_speed"][0, 1] == 10
    assert x["height"][0, 1] == 1.3 and x["tilt"][0, 1] == -0.5


def test_walker_offsets_and_contact_are_distinct():
    r = example(8, 24)
    r["trajectory"][0, 1, -1, [4, 6]] = [4.0, 7.0]
    r["early"][0, 1, -1, 13] = 1
    x = early_changes("walker", r)
    assert x["leg_1_x"][0, 1] == -1 and x["leg_2_x"][0, 1] == 2
    assert x["contact_1"][0, 1] == 0 and x["contact_2"][0, 1] == 1
    r["early"][0, 1, -1, 8] = 0.5
    with pytest.raises(AssertionError):
        early_changes("walker", r)


def test_point_outward_projection_and_origin():
    r = example(4, 4)
    r["trajectory"][0, 1, -1, :] = [3, 4, -3, -4]
    x = early_changes("pointmass", r)
    assert x["distance"][0, 1] == 5 and x["radial_speed"][0, 1] == -5
    assert np.isfinite(x["radial_speed"]).all()


def test_car_road_elevation_is_a_difference():
    r = example(2, 2)
    r["trajectory"][0, 1, -1] = [np.pi / 6, -0.01]
    x = early_changes("car-ars", r)
    assert x["height"][0, 1] == pytest.approx(0.45)
    assert x["velocity"][0, 1] == -0.01


def test_display_keeps_signed_arms_and_no_interval():
    from publication.transfer_tables import interval

    effects = {
        a + "_" + k: {"mean": v, "ci": None}
        for k in ("speed5", "joint_difference", "relative_rate")
        for a, v in (("swap", 0.3), ("random", -0.4))
    }
    shown = rows("swimmer", effects, interval)
    assert len(shown) == 3
    assert all(
        r[1].startswith("+0.3") and r[2].startswith("-0.4") and "insufficient" in r[2] for r in shown
    )
    del effects["random_relative_rate"]
    with pytest.raises(KeyError):
        rows("swimmer", effects, interval)
