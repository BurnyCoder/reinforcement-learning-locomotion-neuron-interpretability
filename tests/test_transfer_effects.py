"""Check paired contrasts and movement-specific observables independently of selection."""

import numpy as np
import pytest

from transfer.outcomes import contrast, movement, reduce_draws


def test_repeated_draws_are_nested_within_unit_and_start():
    identities = np.array([0, 0, 1, 1, 1, 2])
    measurements = np.array([[0, 1, 2, 2, 2, 3], [2, 2, 4, 4, 4, 6.0]])
    np.testing.assert_array_equal(reduce_draws(identities, measurements, 3), [1.25, 3, 4.5])
    with pytest.raises(ValueError):
        reduce_draws(identities, measurements, 4)


def test_paired_contrast_preserves_misses_and_suppresses_low_coverage_intervals():
    d = np.r_[np.zeros(22), np.ones(10)]
    assert contrast(d[:-1])["ci"] is None
    v = contrast(d)
    assert v["mean"] == 10 / 32 and v["nonzero"] == 10
    assert v["ci"][0] > 0
    assert contrast(np.zeros(33))["ci"] == [0.0, 0.0]


def test_short_motion_score_preserves_early_stops():
    pos = np.array([[0.2, 0, 0.1, 0], [0.1, 0, -0.1, 0], [0.0, 0.0, -0.1, 0.0]])
    data = {"trajectory": pos[None, None], "early": pos[None, None, 1:], "steps": np.array([[2]])}
    m = movement("pointmass", data, dt=0.02)
    assert m["distance"][0, 0] == 0.0
    assert m["radial_speed"][0, 0] == 0.0
    car = movement("car-ars", data, dt=1.0)
    assert car["height"][0, 0] == pytest.approx(0.55)
    data["trajectory"] = np.ones((2, 4, 6, 12))
    data["early"] = np.ones((2, 4, 5, 11))
    data["steps"] = np.ones((2, 4), int)
    assert movement("hopper", data, dt=0.008)["speed5"].shape == (2, 4)
