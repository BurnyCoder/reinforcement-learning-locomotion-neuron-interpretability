"""Check dose matching, the sampling contrast and the whole-trip criterion without a new actor call."""

import numpy as np
import pytest

from hopper_hold.design import DRAWS, axes, matched, seeds
from hopper_hold.experiment import perturb
from hopper_hold.analysis import changes, compare, speed


def test_reproducible_distinct_seeds_and_static_directions():
    a = seeds()
    assert a.shape == (64, 17) and np.unique(a).size == a.size
    np.testing.assert_array_equal(a, seeds())
    q = axes(a[1, 1:], 256)
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1)
    assert not np.array_equal(q[0], q[-1])


def test_exclude_self_and_match_activity_including_zeros():
    x = np.arange(80).reshape(4, 20).astype(float)
    x[:, 11] = x[:, 0]
    x[:, 12] = x[:, 0]
    chosen = matched(x, 0)
    assert len(chosen) == len(set(chosen)) == DRAWS
    assert 0 not in chosen and chosen[:2] == [11, 12]


def test_dense_requested_norm_uses_current_candidate_value():
    h = np.array([1.0, 2.0, 3.0], np.float32)
    assert np.array_equal(perturb(h, 1, None), [1.0, 0.0, 3.0])
    q = np.array([-0.6, 0.8, 0])
    edited = perturb(h, 1, q)
    assert np.linalg.norm(edited - h) == pytest.approx(2)
    assert edited[0] < 0 and np.array_equal(h, [1.0, 2.0, 3.0])


def test_absorbing_distance_after_fall_and_first_motor_change():
    assert speed(np.array([1.0, 3.0]), 0.01, 1000) == pytest.approx(0.2)
    a = np.zeros((4, 3))
    b = a.copy()
    b[1, 0] = 1e-7
    b[2, 1] = 1e-5
    assert changes(a, b) == 2 and changes(a, a) == -1


def test_positive_raw_speed_is_insufficient():
    z = np.ones(64)
    draws = np.arange(64)[None, :]
    wins = compare(z + 0.1, z, z, z, False, draws)
    assert wins["pass"] and len(wins["contrasts"]) == 3
    assert not compare(z + 0.1, z, z, z, True, draws)["pass"]
    assert not compare(z + 0.1, z, z + 0.11, z, False, draws)["pass"]
    assert not compare(z + 0.01, z, z, z, False, draws)["pass"]
