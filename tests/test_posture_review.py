"""Audit directly from poses, independent of the runtime's geometry or selection criteria."""

import numpy as np
import pytest

from publication.posture_review import check_doses, physical, repeat_test


def test_measure_against_mujoco_without_controller():
    """Use a real articulated body but independent preconstructed poses."""
    from contextlib import closing

    from locomotion.ant import Ant
    from posture.geometry import aggregates, signals

    q = np.zeros((3, 40, 15))
    rng = np.random.default_rng(42)
    q[:, :, :3] = rng.uniform(0.2, 0.8, (3, 40, 3))
    q[:, :, 3:] = rng.normal(size=(3, 40, 12))
    q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=2, keepdims=True)
    ref = np.zeros(15)
    with closing(Ant()) as env:
        obs, stable = physical(env.env.model, q, ref, np.array([1.0, 0.0]))
    expected = [aggregates(signals(row, [1.0, 0.0])) for row in q]
    np.testing.assert_allclose(obs, expected, rtol=0, atol=1e-10)
    assert not stable.any()


def test_direction_length_can_match_with_wrong_sign():
    x = np.arange(40) * 0.2
    v = np.tile(x, (8, 1))
    check_doses(x, v, abs(v), np.full(8, 40))
    v[2, 14] *= -1
    with pytest.raises(AssertionError):
        check_doses(x, v, abs(v), np.full(8, 40))


def test_independent_comparison_is_paired():
    rng = np.random.default_rng(4242)
    sample = rng.normal(size=128)
    draws = rng.integers(128, size=(10000, 128))
    means = np.sort(sample[draws].mean(axis=1))
    a = repeat_test(sample, draws)
    np.testing.assert_allclose(a, [sample.mean(), *np.quantile(means, [0.025, 0.975, 0.05 / 21])])
