"""Numerical and pairing boundary cases for the independent MountainCar check."""

import numpy as np
import pytest

from scripts.recheck_circuit import check_trip, lower_difference, summarize


def test_zero_discordances_still_allow_losses():
    # Exact upper limit for zero losses under n Bernoulli observations.
    assert lower_difference(np.zeros(256)) == pytest.approx(0.025 ** (1 / 256) - 1)


def test_delay_uses_paired_starts_and_preserves_negative_values():
    data = summarize([-3, 5], 4)
    assert data["mean"] == 1
    assert data["lower"] == -3 and data["upper"] == 5


def test_success_does_not_permit_extra_steps():
    trip = {"hit": True, "steps": 1, "score": 99.9}
    check_trip([0.449, 0.02], [1.0], 2, trip)
    with pytest.raises(AssertionError):
        check_trip([0.449, 0.02], [1.0, 0.0], 2, {**trip, "steps": 2})
