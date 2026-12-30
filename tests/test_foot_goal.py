"""Use known cell means to detect target, pairing, sign and control errors before replay."""

import numpy as np
import pytest

from foot_goal.design import arms, resets, vectors
from foot_goal.analysis import effects, estimate, summarize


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
    assert len(set(r[0] for r in resets())) == 64
    assert len(arms()) == len(set(arms())) == 20
    assert arms()[2:4] == ["full", "maximum"]
    v = vectors(3)
    assert v.shape == (8, 256)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
    np.testing.assert_array_equal(v, vectors(3))
    assert not np.array_equal(v, vectors(4))
