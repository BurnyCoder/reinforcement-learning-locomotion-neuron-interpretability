"""Check sign ties, paired resampling and arm errors against known synthetic data."""

import numpy as np
import pytest

from locomotion.steering import bounds
from publication.steering_audit import audit_bounds, expected_sign, geometry, peer_indices


def test_discrete_ties_and_null_reversal():
    truth = np.array([[0, 1], [0, 0], [1, 0], [1, 2]])
    predicted = np.array([[1, 2], [9, 0], [1, 1], [3, 2]])
    y = expected_sign(truth, predicted)
    np.testing.assert_array_equal(y, [1, 0.5, 0.5, 0])
    np.testing.assert_array_equal(expected_sign(truth[:, ::-1], predicted[:, ::-1]), y)


def test_paired_lower_limits_and_tamper_detection():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(64, 4))
    a[:, 1] = 0
    original = bounds(a)
    for i, rec in enumerate(original):
        audit_bounds(a[:, i], rec)
    original[1]["lower"] = 0.0001
    with pytest.raises(AssertionError):
        audit_bounds(a[:, 1], original[1])


def test_tied_peers_and_position_independent_goals():
    assert peer_indices(2, np.ones(10), np.zeros(10)) == [0, 1, 3, 4, 5, 6, 7, 8]
    obs = np.zeros((2, 29))
    obs[:, -2:] = [[5, 0], [0, 5]]
    goals = np.array([[6, 1], [1, 6.0]])
    geometry(goals, obs, np.array([1.0, 1.0]))
    obs[1, 2] = 1
    with pytest.raises(AssertionError):
        geometry(goals, obs, np.array([1.0, 1.0]))
