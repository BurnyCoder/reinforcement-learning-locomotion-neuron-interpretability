"""Geometry, selection and error-control tests for reports/ant-posture-protocol.md."""

import numpy as np
import pytest

from posture.geometry import aggregates, inspect_geometry, signals
from posture.selection import FEATURES, LEVELS, choose, sets, streams
from posture.statistics import contrasts


def poses(n=40):
    """Gravity, neutral hinges and an upright torso at a known height."""
    q = np.zeros((n, 29))
    q[:, 2:4] = [0.6, 1.0]
    return q


def test_clearance_distinguishes_one_foot_from_flight_and_floor_penetration():
    q = poses()
    q[:, 8] = np.pi / 2
    z = signals(q, np.array([1, 0]))
    assert z.shape == (40, 14)
    np.testing.assert_allclose(z[:, 1], 0.6 - 0.4 * 2**0.5 - 0.08)
    np.testing.assert_allclose(z[:, 2:5], 0.52)
    np.testing.assert_equal(z[:, 8], z[:, 1])
    q[:, 8] = 0
    np.testing.assert_allclose(signals(q, [1, 0])[:, 8], 0.35)
    q[-1, 2] = 0.75
    q[-1, 1] = 1.25
    q[-1, 7] = np.pi / 6
    v = signals(q, [1, 0])
    measured = aggregates(v)
    np.testing.assert_allclose(measured[[0, 5, 8, 9]], [1.25, -0.60375, 0.5, 0.75])


def test_symmetric_pose_with_alternating_ankle_axes():
    q = poses()
    q[:, 8:15:2] = [1, -1, -1, 1]
    np.testing.assert_allclose(signals(q, [1, 0])[:, 1:5], 0.52 - 0.4 * 2**0.5 * np.sin(1))


def test_axis_sign_inversion_and_absorbing_first_arrival():
    q = poses(2)
    q[:, 3:7] = [np.cos(np.pi / 8), 0, np.sin(np.pi / 8), 0]
    q[-1, 3:7] = [0, 1, 0, 0]
    q[-1, 0] = 4.0
    v = signals(q, [0.0, 1.0])
    np.testing.assert_allclose(v[:, 6], [-45, 0])
    np.testing.assert_equal(v[:, -1], [0, 1])
    np.testing.assert_allclose(aggregates(v)[[0, -1]], [-4, 39 / 40])
    with pytest.raises(ValueError):
        signals(np.zeros((1, 29)), [0.0, 1.0])


def test_all_caps_against_independent_mujoco_world_transforms():
    from contextlib import closing

    from locomotion.ant import Ant

    rng = np.random.default_rng(42)
    q = poses(35)
    q[:, 3:15] = rng.standard_normal((len(q), 12))
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    with closing(Ant()) as env:
        assert inspect_geometry(env.env.model, q) < 1e-10


def mock():
    """Give each measure its own unambiguous winner at the observed maximum."""
    rng = np.random.default_rng(43)
    data = rng.uniform(size=(64, 1024))
    data[:5] = 0
    stats = sets(data.reshape(-1, 4, 256), np.arange(len(data)))
    delta = np.zeros((16, 1024, 4, 14))
    for k, j in enumerate((0, 3, 5, 6, 8, 12, 13)):
        delta[:, [553, 2, 3, 4, 5, 6, 7][k], 2, j] = [2, 0.3, 0.2, -12, 0.14, -30, 0.4][k]
    ok = np.ones(delta.shape[:-1], dtype=bool)
    return delta, ok, stats


def test_selection_protects_prior_choices_and_prefers_in_range():
    d, ok, s = mock()
    d[:, 217, 2, 3] = 3
    d[:, 2, 3, 3] = 3
    d[:, 15, 2, 1] = 5
    ok[1, 15, 2] = False
    ok[:, 7, 2] = False
    picked = choose(d, ok, s)
    assert [c["index"] for c in picked] == [553, 2, 3, 4, 5, 6, 7]
    assert [c["sign"] for c in picked] == [1, 1, 1, -1, 1, -1, 1]
    assert picked[1]["level_id"] == 2
    assert picked[1]["feature"] == 3 and picked[5]["feature"] == 12
    assert not any(c["diagnostic"] for c in picked)
    banned = {217, 802, 259} | {c["index"] for c in picked}
    assert all(len(set(c["peers"]) - banned) == 8 for c in picked)
    assert len(LEVELS) == 4 and len(FEATURES) == 7


def test_explicit_above_range_and_unsuccessful_screen():
    d, ok, s = mock()
    d[:, 2, 2, :] = 0
    d[:, 9, 3, 2] = 0.22
    d[:, 3] = 0
    candidates = choose(d, ok, s)
    assert candidates[1]["above"] and candidates[1]["index"] == 9
    assert candidates[2]["diagnostic"]


def test_bounds_reject_peer_ties_and_unstable_noninversion():
    n = 128
    y = np.ones((n, 7, 3)) * 20
    y[:, 2, 2] = 0
    stable = np.ones((n, 7), bool)
    stable[:, [0, 6]] = False
    rows = contrasts(y, stable, [False] * 7, 6)
    assert [r["passed"] for r in rows] == [False, True, False, True, True, True, True]
    assert rows[-1]["example"] == 0
    assert rows[2]["tests"][2]["lower"] == 0


def test_new_streams_share_no_body_seed():
    seeds = streams()
    fresh = [item[0] for batch in seeds.values() for item in batch]
    assert len(set(fresh)) == 2 + 16 + 128 + 64
