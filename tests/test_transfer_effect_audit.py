"""Numerical checks for donor projections, eligibility and control summaries."""

import numpy as np
import pytest

from publication.transfer_effect_audit import peer_order, projections, verify_interval


def test_donor_projection_reverses_and_identical_is_zero():
    # The second axis is orthogonal and must never increase the donor projection.
    x = np.array([[[0.0, 0.0], [0.5, 1.0], [1, 0]], [[1, 0], [0.5, -1], [0.0, 0.0]]])
    np.testing.assert_array_equal(projections(x, 0), [[0, 0.5, 1], [0, 0.5, 1]])
    x[1, 0] = x[0, 0]
    np.testing.assert_array_equal(projections(x, 0), np.zeros((2, 3)))


def test_same_layer_average_ranks_tie_break():
    positive = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    magnitude = np.ones(10)
    assert peer_order(positive, magnitude)[2] == [0, 4, 6, 8, 1, 3, 5, 7]


def test_constant_resamples_and_small_support():
    verify_interval(np.ones(32), {"mean": 1.0, "nonzero": 32, "ci": [1.0, 1.0]})
    verify_interval(np.zeros(31), {"mean": 0.0, "nonzero": 0, "ci": None})
    with pytest.raises(AssertionError):
        verify_interval(np.ones(32), {"mean": 1.0, "nonzero": 32, "ci": [0.9, 1.0]})
    with pytest.raises(AssertionError):
        verify_interval(np.ones(31), {"mean": 1.0, "nonzero": 31, "ci": [1.0, 1.0]})
