"""Check the Gym 0.21.0 BipedalWalker accounting before studying its PPO policy."""

import copy

import numpy as np
import pytest

from publication.transfer_audit import audit_walker


def steps():
    """Positive and negative shaping increments with nonzero torque on separate motors."""
    state = np.zeros((3, 8))
    state[:, 0] = [3.0, 3.03, 3.09]
    state[:, 2:4] = [[1, 0], [1, -2], [3, 1]]
    obs = np.zeros((3, 24), np.float32)
    obs[:, 0] = [0.125, -0.25, 0.125]
    obs[:, 2:4] = [[0.12, 0], [0.12, -0.16], [0.36, 0.08]]
    obs[:, 8] = [1, 0, 1]
    obs[:, 14:] = 1
    return {
        "cap": 1600,
        "dt": 0.02,
        "state": state,
        "obs": obs[:-1],
        "final_obs": obs[-1],
        "action": np.array([[0.25, -0.25, 0, 0], [0, 0, 0.5, -0.5]], np.float32),
        "reward": np.array([0.13 - 0.625 - 0.014, 0.26 + 0.625 - 0.028]),
        "arrived": np.zeros(3, bool),
        "fell": np.zeros(3, bool),
    }


def test_velocity_reward_and_observation_alignment():
    good = steps()
    audit_walker(good)
    for k, i, v in (
        ("reward", slice(None), good["reward"][::-1]),
        ("obs", (1, 8), 0.5),
        ("obs", (0, 14), -1e-4),
        ("obs", (0, 0), 0),
        ("final_obs", 2, 0.08),
        ("action", (1, 2), 1),
        ("fell", 2, True),
        ("arrived", 2, True),
    ):
        bad = copy.deepcopy(good)
        bad[k][i] = v
        with pytest.raises(AssertionError):
            audit_walker(bad)


def test_finish_is_strict_and_fall_overrides_both_reward_and_finish():
    t = steps()
    finish = 190 * (14 / 30)
    for x in (finish, np.nextafter(finish, np.inf)):
        t["state"][-1, 0] = x
        t["reward"][-1] = (x - 3.03) * 130 / 30 + 0.625 - 0.028
        t["arrived"][-1] = x > finish
        audit_walker(t)
    t["fell"][-1] = True
    t["reward"][-1] = -100
    with pytest.raises(AssertionError):
        audit_walker(t)
    t["arrived"][-1] = False
    audit_walker(t)
    t["state"][-1, 0] = -0.01
    audit_walker(t)
    t["fell"][-1] = False
    with pytest.raises(AssertionError):
        audit_walker(t)
