"""Round-trip the Hub export without pulling a model or opening held-out data."""

import itertools

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from hub.goalreachant import action, load_actor


def test_safetensors_single_state_and_limits(tmp_path):
    """Cover both the ReLU stack and the deterministic motor transformation."""
    path = tmp_path / "model.safetensors"
    widths = (29, 256, 256, 256, 256, 8)
    weights = {}
    for i, (n, m) in enumerate(itertools.pairwise(widths)):
        weights[f"{2 * i}.weight"] = torch.eye(m, n)
        weights[f"{2 * i}.bias"] = torch.zeros(m)
    save_file(weights, path)
    actor = load_actor(path)
    x = np.arange(-3, 26, dtype=np.float64)
    expected = np.tanh(np.maximum(x[:8], 0))
    np.testing.assert_allclose(action(actor, x), expected, atol=1e-6, rtol=0)
    for invalid in [np.zeros(27), np.full(29, np.nan), np.zeros((1, 29))]:
        with pytest.raises(ValueError):
            action(actor, invalid)
    del weights["8.bias"]
    save_file(weights, path)
    with pytest.raises(RuntimeError):
        load_actor(path)
