"""Numerical tests with analytical matrices. No archive or simulator is required."""

import numpy as np
import pytest
import torch

from transfer.actor import Actor, standardize, stream


def sample(key):
    # The second hidden layer mixes units. Its first pre-activation is x0 - x1.
    params = [
        (torch.eye(2), torch.tensor([0.0, 0.0])),
        (torch.tensor([[1.0, -1.0], [1.0, 1.0]]), torch.zeros(2)),
        (torch.tensor([[1.0, 2.0]]), torch.tensor([-0.5])),
    ]
    return Actor(key, params, None)


def test_reference_standardization_keeps_original_dtype_until_subtraction():
    config = {
        "mean": np.array([1e8, -2.0]),
        "variance": np.array([4.0, 1.0]),
        "clip": 3.0,
        "epsilon": 1e-8,
    }
    x = np.array([1e8 + 1, 100.0])
    result = standardize(x, config)
    np.testing.assert_array_equal(result, [0.5, 3.0])
    assert result.dtype == np.float32
    assert x[1] == 100
    with pytest.raises(ValueError):
        standardize(np.array([np.nan, 0.0]), config)


@pytest.mark.parametrize("key", ["car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker"])
def test_continue_from_either_hidden_layer_and_bound_command(key):
    a = sample(key)
    x = np.array([2.0, -1.0])
    z = a.trace(x)
    assert z.action.shape == (1,)
    assert z.raw.shape == (1,)
    np.testing.assert_array_equal(z.scaled, x)
    if key in ("car-ars", "pointmass", "hopper"):
        np.testing.assert_array_equal(z.hidden[0], [2, 0])
        np.testing.assert_array_equal(z.hidden[1], [2, 2])
        assert z.raw[0] == 5.5
    else:
        np.testing.assert_allclose(z.hidden[0], np.tanh(x), atol=1e-7)
    if key in ("car-ars", "pointmass"):
        np.testing.assert_allclose(z.action, np.tanh(z.raw), atol=1e-7)
        assert z.action[0] < 1
    else:
        assert np.array_equal(z.action, z.raw.clip(-1, 1))
    for layer, h in enumerate(z.hidden):
        raw, command = a.resume(layer, h)
        assert np.array_equal(command, z.action)
        assert np.array_equal(raw, z.raw)
        raw, command = a.resume(layer, np.stack((h, np.zeros_like(h))))
        assert command.shape == (2, 1)
        assert raw[1] == pytest.approx([-0.5])


def test_reject_unknown_key_and_malformed_edits():
    with pytest.raises(ValueError):
        sample("unknown")
    actor = sample("car-ppo")
    for layer, value in ((-1, [1, 2]), (2, [1, 2]), (0, [1, 2, 3]), (1, [1, np.inf])):
        with pytest.raises(ValueError):
            actor.resume(layer, np.asarray(value))


def test_stream_identity_is_independent_of_invocation_order():
    names = [
        (k, p, i, j)
        for k in ("car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")
        for p in ("pilot", "discovery", "validation", "test", "circuit")
        for i in range(256)
        for j in (0, 1)
    ]
    seeds = [stream(*args) for args in names]
    assert len(set(seeds)) == len(names)
    assert [stream(*args) for args in names[::-1]] == seeds[::-1]
    assert min(seeds) >= 0 and max(seeds) < 2**32
