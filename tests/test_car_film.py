"""Check the real hill and the timing of the supplementary recording."""

import numpy as np

from publication.car_film import hill, marker, states


def test_projected_slope_and_goal():
    assert np.isclose(hill(-np.pi / 6), 0.10)
    bottom = marker(-np.pi / 6)
    flag = marker(0.45)
    assert bottom[0] < flag[0] and bottom[1] > flag[1]
    assert np.isclose(bottom[2], 0)
    assert np.isclose(np.tan(flag[2]), -1.35 * np.cos(3 * 0.45))


def test_keep_first_arrival_but_never_manufacture_action():
    q = np.array([[0.4, 0.015], [0.46, 0.06]])
    a = np.array([[0.65]])
    np.testing.assert_equal(states(q, a, 0)[0], q[0])
    assert np.isclose(states(q, a, 0)[1], 0.65)
    last, command = states(q, a, 14)
    np.testing.assert_equal(last, q[-1])
    assert command is None


def test_comparison_subtracts_within_each_pass_before_averaging():
    from publication.car_control import paired_delays

    times = np.zeros((2, 2, 18))
    times[0, 0, 1] = 9
    times[0, 1, 1] = 1
    times[0, 0, 0] = 12
    times[0, 0, 3] = 16
    times[1, 1, 17] = 32
    assert paired_delays([4, 6], times) == [[4, -1.0, 4.0, 5.0], [6, 0.0, 0.0, -2.0]]
