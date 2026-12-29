"""Independent time, reward, angle and endpoint checks for the forward-motion tasks."""

import copy

import numpy as np
import pytest

from publication.transfer_audit import audit_forward


def swimmer():
    """Equal total return after swapping the rewards can conceal wrong temporal alignment."""
    state = np.zeros((3, 10))
    state[:, 0] = [0, 0.01, 0.031]
    state[:, 2:] = np.arange(24).reshape(3, 8) / 125
    obs = np.column_stack([state[:, 2:], [1, 0.999, 0.998]]).astype(np.float32)
    return {
        "dt": 0.04,
        "cap": 1000,
        "state": state,
        "obs": obs[:-1],
        "final_obs": obs[-1],
        "action": np.array([[0.25, 0], [0.5, 0.5]], np.float32),
        "reward": np.array([0.25 - 0.0001 / 16, 0.525 - 0.0001 / 2]),
        "fell": np.zeros(3, bool),
    }


def test_swimmer_time_and_per_step_rewards():
    good = swimmer()
    audit_forward("swimmer", good)
    for k in ("reward", "obs", "final_obs", "fell", "dt"):
        bad = copy.deepcopy(good)
        if k == "reward":
            bad[k] = bad[k][::-1]
        elif k == "obs":
            bad[k][0, -1] = 0.999
        elif k == "final_obs":
            bad[k][-1] = 0
        elif k == "dt":
            bad[k] = 0.08
        else:
            bad[k][-1] = True
        with pytest.raises(AssertionError):
            audit_forward("swimmer", bad)


@pytest.mark.parametrize(("column", "boundary"), [(1, 0.7), (2, 0.2), (2, -0.2), (7, 100.0)])
def test_hopper_exact_unhealthy_boundary_gets_living_bonus(column, boundary):
    state = np.zeros((3, 12))
    state[:, 0] = [0, 0.008, 0.024]
    state[:, 1] = 1.25
    state[:, 10] = [-12, 11, 0]
    state[-1, column] = boundary
    obs = np.column_stack((state[:, 1:6], np.clip(state[:, 6:], -10, 10)))
    good = {
        "state": state,
        "obs": obs[:-1],
        "final_obs": obs[-1],
        "dt": 0.008,
        "cap": 1000,
        "action": np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], np.float32),
        "reward": np.array([2 - 0.001, 3 - 0.002]),
        "fell": np.array([False, False, True]),
    }
    audit_forward("hopper", good)
    bad = copy.deepcopy(good)
    bad["fell"][-1] = False
    with pytest.raises(AssertionError):
        audit_forward("hopper", bad)
    bad = copy.deepcopy(good)
    bad["reward"][-1] -= 1
    with pytest.raises(AssertionError):
        audit_forward("hopper", bad)
    bad = copy.deepcopy(good)
    bad["obs"][1, -2] = 11.0
    with pytest.raises(AssertionError):
        audit_forward("hopper", bad)
