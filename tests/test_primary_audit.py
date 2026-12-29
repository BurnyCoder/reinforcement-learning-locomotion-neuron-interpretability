"""Known-case tests for independent error pooling and crossed confidence intervals."""

import numpy as np
import pytest

from locomotion.rules import intervals
from publication.primary_audit import audit_intervals, trip_energy


def test_independent_energy_respects_unequal_trip_lengths():
    frames = np.asarray([[3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
    np.testing.assert_equal(trip_energy(frames, np.array([0, 1, 1, 1])), [25.0, 2.0])
    with pytest.raises(ValueError):
        trip_energy(frames, np.array([0, 2, 2, 2]))


def test_pooled_delta_and_bounds_match_registered_implementation():
    """Compare independent contractions and bootstrap code on heterogeneous energy."""
    gen = np.random.default_rng(411)
    base = gen.uniform(0.1, 10, (4, 9))
    loss = gen.uniform(0.1, 8, (4, 5, 9))
    registered = intervals(base, loss)
    check = audit_intervals(base, loss, registered)
    assert check["replicates"] == 10_000
    np.testing.assert_allclose(check["overall"], [registered["delta"], *registered["ci"]])
    registered["ci"][1] += 0.003
    with pytest.raises(AssertionError):
        audit_intervals(base, loss, registered)


def test_same_error_over_all_rotations_gives_no_effect_even_after_resampling():
    base = np.asarray([[50.0, 3.0, 1.0], [2.0, 8.0, 1.0]])
    loss = np.repeat(base[:, None, :], 6, axis=1)
    result = audit_intervals(base, loss, intervals(base, loss))
    np.testing.assert_allclose(result["overall"], 0, atol=1e-14)
    np.testing.assert_allclose(result["layers"], 0, atol=1e-14)


def test_negative_skill_and_a_strictly_worse_native_method_are_retained():
    base = np.ones((1, 4))
    loss = np.stack((base * 2, base, base), axis=1)
    result = audit_intervals(base, loss, intervals(base, loss))
    np.testing.assert_equal(result["overall"], [-1.0, -1.0, -1.0])
