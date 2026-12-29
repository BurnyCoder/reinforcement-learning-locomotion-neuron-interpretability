"""Verify the frozen controller interface and deterministic simulator branches.

Use synthetic weights only. The experiment checks the real artifact separately.
"""

import numpy as np
import pytest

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
    target, donor_h, _ = actor.forward(donor)
    for layer in range(4):
        sham, _, _ = actor.forward(recipient, patch=(layer, lambda h: h.copy()))
        swapped, edited, _ = actor.forward(recipient, patch=(layer, lambda _: donor_h[layer]))
        np.testing.assert_array_equal(sham, original)
        np.testing.assert_array_equal(edited[layer], donor_h[layer])
        np.testing.assert_allclose(swapped, target, rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        actor.forward(recipient, patch=(4, lambda h: h))
    with pytest.raises(ValueError):
        actor.forward(recipient, patch=(0, lambda h: h[0]))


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
