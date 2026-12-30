"""Use known cell means to detect target, pairing, sign and control errors before replay."""

import numpy as np
import pytest

from foot_goal.analysis import effects, estimate, summarize
from foot_goal.design import arms, resets, vectors


def fixture():
    """Large target and history offsets should cancel exactly within each matched pose."""
    base = np.arange(64 * 4).reshape(64, 2, 2, 1)
    y = np.broadcast_to(base, (*base.shape[:3], 20)).copy()
    y[:, :, 0, 2] += [4, 2]
    y[:, :, 1, 2] += [-3, 1]
    y[:, :, 0, 4] += 8
    y[:, :, 1, 12] += 16
    return y


def test_cancel_before_averaging():
    result = effects(fixture())
    np.testing.assert_array_equal(result, np.tile([4, 3, 1, 3, 6], (64, 1)))
    np.testing.assert_array_equal(effects(fixture()[:, ::-1]), result)
    np.testing.assert_array_equal(effects(fixture()[:, :, ::-1])[:, 0], -result[:, 0])
    with pytest.raises(ValueError):
        effects(fixture()[:, :, :, :-1])


def test_preregistered_resampling_and_gate():
    values = fixture()
    values[:, :, 0, 2] += np.arange(len(values))[:, None]
    e = effects(values)
    draw = np.random.default_rng([20261229, 901, 8, 999]).integers(64, size=(10000, 64))
    expected = np.quantile(e[:, 0][draw].mean(axis=1), [0.01, 0.025, 0.975])
    item = estimate(e)["interaction"]
    np.testing.assert_allclose([item["lower"], *item["ci"]], expected)
    assert item["mean"] == pytest.approx(35.5)
    assert summarize(values)["reversal"]
    # A true interaction can occur while both effects are positive.
    values[:, :, 1, 2] += 2
    assert summarize(values)["direction"] and not summarize(values)["reversal"]
    assert not summarize(np.zeros_like(values))["controls"]
    assert summarize(fixture())["example"] == 0


def test_same_body_is_the_sampling_unit():
    values = fixture()
    values[:, 0, 0, 2] += np.arange(64)
    values[:, 1, 0, 2] -= np.arange(64)
    assert estimate(effects(values))["interaction"]["ci"] == pytest.approx([4, 4])


def test_inputs_are_separate_and_paired():
    assert len({r[0] for r in resets()}) == 64
    assert len(arms()) == len(set(arms())) == 20
    assert arms()[2:4] == ["full", "maximum"]
    v = vectors(3)
    assert v.shape == (8, 256)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
    np.testing.assert_array_equal(v, vectors(3))
    assert not np.array_equal(v, vectors(4))


def test_goal_change_preserves_all_other_inputs():
    from types import SimpleNamespace

    from foot_goal.trials import redirect

    obs = np.arange(29, dtype=float)

    def replace(goal):
        return np.r_[obs[:-2], goal - env.xy]

    point = SimpleNamespace(
        integration=obs[:12].copy(), torso_position=obs[12:15], body_rng={}, goal_rng={}, elapsed=4
    )
    env = SimpleNamespace(
        xy=np.array([0.123, 0.111]),
        restore=lambda snapshot: obs,
        snapshot=lambda: point,
        set_goal=replace,
    )
    _, x = redirect(env, point, np.array([0.0, -1.0]))
    np.testing.assert_array_equal(x[:-2], obs[:-2])
    np.testing.assert_allclose(x[-2:], [0, -9])
    env.set_goal = lambda goal: np.r_[1 + obs[:-2], goal - env.xy]
    with pytest.raises(AssertionError):
        redirect(env, point, np.array([1.0, 0.0]))


def test_record_replay_detects_copied_controls():
    from foot_goal.audit import check_doses

    x = np.zeros((2, 2, 20, 40))
    x[:, :, 2] = 3
    x[:, :, 12:] = 3
    steps = np.full((2, 2, 20), 40)
    steps[0, 1, -1] = 34
    x[0, 1, -1, 34:] = 0
    check_doses(x, x, steps)
    x[0, 1, -1, 33] = 4
    with pytest.raises(AssertionError):
        check_doses(x, x, steps)
