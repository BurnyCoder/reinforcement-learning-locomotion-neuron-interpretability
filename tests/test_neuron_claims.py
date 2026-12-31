"""Small counterexamples to pooling frames, averaging ratios and rewarding invalid choices."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "neuron_claims", Path(__file__).parents[1] / "scripts/verify_neuron_claims.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_trip_moments_and_ratio():
    # One short and one long trip. Both contribute half the discovery weight.
    h = np.array([[0, 3], [2, 3], [2, 3], [2, 3]])
    mean, std = audit.moments(h, np.array([0, 1, 1, 1]))
    np.testing.assert_allclose(mean, [1, 3], atol=1e-14)
    np.testing.assert_allclose(std, [1, 0], atol=1e-14)
    # Perfect on the low-energy trip, zero skill on the high-energy one.
    assert audit.skill(np.array([1.0, 9.0]), np.array([0.0, 9.0])) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        audit.skill(np.zeros(2), np.ones(2))


def test_invalid_choice_and_tie():
    np.testing.assert_array_equal(
        audit.credit(np.array([0, 0, -1, 1, 1]), np.array([0, 1, -1, -1, 0])),
        [0, 0.5, 1, 0, 0],
    )


def test_identical_descriptions_cannot_beat_shuffle():
    labels = np.array([[1, 0], [1, -1], [1, 1], [-1, -1]])
    guesses = np.array([[1, -1], [1, -1], [-1, 1], [-1, 1]])
    np.testing.assert_array_equal(audit.shuffle(labels, guesses, [2]), audit.credit(labels, guesses))
