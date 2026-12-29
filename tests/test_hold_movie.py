"""Check time direction, scale, angle unwrapping and released/arrived labels before video rendering."""

import numpy as np
from publication.hold_movie import point_map, series, status, times
from sustained.design import HOLD, WARM


def test_common_map_reverses_only_image_y():
    data = [np.array([[0, 0], [1, 1], [2, 1]]), np.array([[0, 0], [1, -1]])]
    coords, s = point_map(data, np.array([9.0, 0]), np.array([1.0, 0.0]), (15, 20, 600, 220))
    np.testing.assert_equal(coords[0][0], coords[1][0])
    np.testing.assert_allclose(coords[0][1] - coords[0][0], [s, -s])
    np.testing.assert_allclose(coords[1][1] - coords[1][0], [s, s])
    rotated = [x @ np.array([[0.0, 1.0], [-1.0, 0.0]]) for x in data]
    other, z = point_map(rotated, np.array([0.0, 9]), np.array([0.0, 1.0]), (15, 20, 600, 220))
    np.testing.assert_allclose(s, z)
    np.testing.assert_allclose(coords[0], other[0])


def test_scalar_and_labels_match_actual_intervention_interval():
    q = np.zeros((WARM + HOLD + 2, 29))
    q[:, 0] = np.arange(len(q))
    a = np.deg2rad(10 * q[:, 0])
    q[:, 3], q[:, 6] = np.cos(a / 2), np.sin(a / 2)
    s = series(q, np.array([1.0, 0.0]))
    np.testing.assert_allclose(s[WARM], [0, 0, 0])
    np.testing.assert_allclose(s[WARM + HOLD], [0, 400, -40])
    assert status(WARM - 1) == "Before"
    assert status(WARM) == "Hold"
    assert status(WARM + HOLD) == "Release"
    indexes = times(len(q))
    assert indexes[0] == 0 and indexes[-1] == len(q) - 1
    assert set(indexes) == set(range(len(q)))
    assert np.all(np.diff(indexes) >= 0)
