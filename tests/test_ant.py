"""Verify the frozen controller interface and deterministic simulator branches.

Use synthetic weights only. The experiment checks the real artifact separately.
"""

import numpy as np
import pytest
import torch

from locomotion.ant import ACTION_NAMES, OBS_NAMES, Actor, Ant
from locomotion.checkpoint import ARCHIVE_NAME, fetch_checkpoint


@pytest.fixture
def actor():
    """Provide nondegenerate arrays with the saved SAC actor's exact shapes."""
    rng = np.random.default_rng(42)
    widths = (29, 256, 256, 256, 256, 8)
    weights = tuple(
        rng.normal(0, 0.045, (nout, nin)).astype(np.float32)
        for nin, nout in zip(widths, widths[1:])
    )
    biases = tuple(rng.normal(0, 0.1, n).astype(np.float32) for n in widths[1:])
    return Actor(weights, biases)


def test_reject_altered_download_before_deserialization(tmp_path):
    """A local cache hit must still validate against the frozen digest."""
    path = tmp_path / ARCHIVE_NAME
    path.write_bytes(b"not the archived policy")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_checkpoint(tmp_path)
    assert path.read_bytes() == b"not the archived policy"


def test_action_reference_and_layer_swaps(actor):
    """Replacing an entire hidden layer must recover the donor's next action."""
    obs = np.random.default_rng(8).normal(size=(3, 29))
    actions, hidden, mu = actor.forward(obs)
    assert (actions.shape, hidden.shape, mu.shape) == ((3, 8), (3, 4, 256), (3, 8))
    assert actions.dtype == hidden.dtype == mu.dtype == np.float32
    np.testing.assert_allclose(actions, actor.reference(obs), rtol=0, atol=1e-6)
    np.testing.assert_allclose(actions, np.tanh(mu), rtol=0, atol=1e-7)
    assert np.min(hidden) >= 0
    recipient, donor = obs[:2]
    original, _, _ = actor.forward(recipient)
    target, donor_h, donor_mu = actor.forward(donor)
    for layer in range(4):
        sham, _, _ = actor.forward(recipient, patch=(layer, lambda h: h.copy()))
        swapped, edited, swapped_mu = actor.forward(recipient, patch=(layer, lambda _: donor_h[layer]))
        np.testing.assert_array_equal(sham, original)
        np.testing.assert_array_equal(edited[layer:], donor_h[layer:])
        np.testing.assert_array_equal(swapped_mu, donor_mu)
        np.testing.assert_array_equal(swapped, target)
    with pytest.raises(ValueError):
        actor.forward(recipient, patch=(4, lambda h: h))
    with pytest.raises(ValueError):
        actor.forward(recipient, patch=(0, lambda h: h[0]))


def test_large_single_observations_match_torch_modules(actor):
    """Compare every hidden value, mean and action for one-observation SB3 batches.

    Large velocities amplify differences from changing the float32 reduction order.
    Construct separate Linear modules directly from the synthetic fixture.
    """
    rng = np.random.default_rng(16)
    observations = rng.normal(size=(96, 29)) * np.geomspace(1, 1000, 96)[:, None]
    low, high = -np.ones(8, np.float32), np.ones(8, np.float32)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        layers = []
        for weight, bias in zip(actor.weights, actor.biases, strict=True):
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
            layer.weight.copy_(torch.tensor(weight))
            layer.bias.copy_(torch.tensor(bias))
            layers.append(layer)
        for row in observations:
            x = torch.tensor(row.reshape(1, 29)).float()
            trace = []
            for layer in layers[:-1]:
                x = torch.relu(layer(x))
                trace.append(x.numpy()[0])
            mu = layers[-1](x)
            scaled = torch.tanh(mu).numpy()
            target = low + 0.5 * (scaled + 1.0) * (high - low)
            action, hidden, mean = actor.forward(row)
            np.testing.assert_array_equal(hidden, np.stack(trace))
            np.testing.assert_array_equal(mean, mu.numpy()[0])
            np.testing.assert_array_equal(action, target[0])


def test_nested_patch_axes_and_negative_strides(actor):
    """Patches retain leading axes and can supply signed, noncontiguous NumPy views."""
    obs = np.random.default_rng(11).normal(size=(2, 3, 29)).astype(np.float32)[..., ::-1]
    obs.flags.writeable = False
    donor = np.full((2, 3, 256), -0.75, dtype=np.float32)[..., ::-1]

    def replace(values):
        assert isinstance(values, np.ndarray) and values.shape == donor.shape
        assert torch.is_inference_mode_enabled()
        return donor

    actions, hidden, means = actor.forward(obs, patch=(2, replace))
    assert actions.shape == means.shape == (2, 3, 8)
    assert hidden.shape == (2, 3, 4, 256)
    np.testing.assert_array_equal(hidden[..., 2, :], donor)
    flat = actor.forward(obs.reshape(-1, 29), patch=(2, lambda _: donor.reshape(-1, 256)))
    for array, expected in zip((actions, hidden, means), flat, strict=True):
        np.testing.assert_array_equal(array, expected.reshape(array.shape))


@pytest.fixture
def ant():
    """Release every simulator instance even when a branch assertion fails."""
    env = Ant()
    try:
        yield env
    finally:
        env.close()


def test_ant_observation_and_reset_streams(ant):
    """Check original shared-seed reset and independent goal resampling."""
    obs = ant.reset(9, 9)
    assert obs.shape == (len(OBS_NAMES),) == (29,)
    assert ACTION_NAMES[:2] == ("hip_4", "ankle_4")
    angle, radius = np.random.default_rng(9).uniform(size=2)
    expected = 10 * radius * np.array([np.cos(2 * np.pi * angle), np.sin(2 * np.pi * angle)])
    np.testing.assert_array_equal(ant.goal, expected)
    np.testing.assert_array_equal(obs[-2:], ant.goal - ant.xy)
    new = ant.reset(9, 17)
    np.testing.assert_array_equal(new[:-2], obs[:-2])
    assert not np.array_equal(new[-2:], obs[-2:])
    np.testing.assert_array_equal(ant.set_goal(expected), obs)


def test_first_hit_preserves_the_original_target(ant):
    """An arrival cannot silently switch the goal before the scorer sees it."""
    ant.reset(42, 70)
    original = ant.xy.copy()
    ant.set_goal(original)
    obs, reward, info = ant.step(np.zeros(8))
    assert info["hit"] and info["distance"] <= 0.20
    np.testing.assert_array_equal(ant.goal, original)
    np.testing.assert_array_equal(obs[-2:], original - ant.xy)
    assert reward == info["goal_reward"] + info["reward_ctrl"] + info["reward_survive"]


def test_midflight_branch_replays_identically(ant):
    """Restore after contacts and a new reset, including the solver warm start."""
    ant.reset(23, 5)
    actions = np.random.default_rng(1).uniform(-1, 1, (45, 8))
    for action in actions[:20]:
        current, _, _ = ant.step(action)
    state = ant.snapshot()
    baseline = [ant.step(action) for action in actions[20:]]
    final = ant.snapshot()
    ant.reset(72, 1)
    np.testing.assert_array_equal(ant.restore(state), current)
    for action, (expected_obs, expected_reward, expected_info) in zip(actions[20:], baseline):
        obs, reward, info = ant.step(action)
        np.testing.assert_array_equal(obs, expected_obs)
        assert reward == expected_reward and info == expected_info
    replay = ant.snapshot()
    assert replay.elapsed == final.elapsed
    np.testing.assert_array_equal(replay.integration, final.integration)
