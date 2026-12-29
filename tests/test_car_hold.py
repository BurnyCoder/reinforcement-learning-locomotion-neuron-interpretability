"""Tests for additional controls and the recorded MountainCar film."""

import numpy as np
import pytest

from supplement.car_hold import change, contrasts, median_location, vector


def test_car_trajectory_cannot_ignore_arrivals_or_motion_errors():
    from publication.transfer_audit import car_motion

    q = np.array([[0, 0], [-0.0025, -0.0025]], np.float32)
    a = np.zeros((1, 1))
    np.testing.assert_array_equal(car_motion(q, a), [False])
    q[1, 0] = 0
    with pytest.raises(AssertionError):
        car_motion(q, a)


def test_random_uses_signed_dose_and_fixed_unit_vector():
    v = vector(8, 3, 1, 7)
    np.testing.assert_array_equal(v, vector(8, 3, 1, 7))
    assert not np.allclose(v, vector(8, 3, 0, 7))
    x = np.arange(8, dtype=np.float32)
    y, amount = change(x, 2, None, None)
    np.testing.assert_array_equal(y, [0, 1, 0, 3, 4, 5, 6, 7])
    assert amount == -2 and x[2] == 2
    new, delta = change(x, 2, v, amount)
    np.testing.assert_allclose(new - x, -2 * v, atol=5e-7)
    assert delta == amount
    np.testing.assert_equal(change(x, 2, v, 0)[0], x)


def test_choose_one_direction_but_keep_the_reset_as_sampling_unit():
    delay = np.array([[7, 6], [1, 8], [1, 9]])
    assert median_location(delay) == (0, 0)
    # Opposite differences cancel inside every reset, even though the directions vary.
    steps = np.zeros((4, 2, 18))
    steps[:, 0, 1] = 12
    steps[:, 1, 1] = 8
    steps[:, :, 2:10] = 10
    steps[:, :, 10:] = 5
    stats = contrasts(steps)
    assert stats["original"]["mean"] == 10
    assert stats["peer"]["ci"] == [0, 0]
    assert stats["random"]["ci"] == [5, 5]
