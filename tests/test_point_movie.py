"""Require correct coordinate axes, shared plotting scale and paired PointMass poses."""

import numpy as np
import pytest

from publication.point_movie import SIZE, bounds, frame, project, series


def test_equal_scale_and_actual_physics():
    path = np.zeros((35, 201, 4))
    path[1, 80, 0] = 0.14
    path[18, 80, 1] = -0.18
    path[10, 80, 0] = 0.01
    path[27, 80, 1] = 0.02
    paths = series(path)
    np.testing.assert_array_equal(paths[0, :, 80], [[0, 0], [0.01, 0], [0.14, 0]])
    np.testing.assert_array_equal(paths[1, :, 80], [[0, 0], [0, 0.02], [0, -0.18]])
    span = bounds(paths)
    assert span > 0.18
    for j in (0, 1):
        p = project(np.array([[0, 0], [0.1, 0], [0, 0.1]]), span, j)
        assert p[1, 0] > p[0, 0] and p[2, 1] < p[0, 1]
        assert p[1, 0] - p[0, 0] == pytest.approx(p[0, 1] - p[2, 1])
    choices = [{"layer": 1, "unit": 10, "level": 3.0}, {"layer": 0, "unit": 23, "level": 1.0}]
    tests = [{"mean": 0.13, "ci": [0.10, 0.14]}] * 7
    d = {"result": {"example": 0, "n": 128, "tests": tests}, "choices": choices}
    for i in [0, 80, 200]:
        assert frame(i, paths, d, span).size == SIZE
    path[27, 0, 1] = 0.0001
    with pytest.raises(ValueError):
        series(path)


def test_missing_pose_or_nonfinite_must_fail():
    with pytest.raises(ValueError):
        series(np.zeros((35, 200, 4)))
    with pytest.raises(ValueError):
        series(np.full((35, 201, 4), np.nan))
