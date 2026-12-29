"""Check independent trajectory accounting on cases with known answers."""

import math

import numpy as np
import pytest

from publication.transfer_audit import action_error, audit_car, audit_outcome


def car():
    """The first step reaches the flag. Reward includes a nonzero effort cost."""
    x, v, u = 0.445, 0.01, 0.5
    v1 = v + 0.0015 * u - 0.0025 * math.cos(3 * x)
    end = np.array([x + v1, v1], np.float32)
    return {
        "state": np.array([[x, v], end]),
        "action": np.array([[u]], np.float32),
        "obs": np.array([[x, v]], np.float32),
        "final_obs": end,
        "reward": np.array([100.0 - 0.025]),
        "arrived": np.array([False, True]),
    }


def test_car_state_flag_and_effort():
    audit_car(car())
    for name in ("action", "state", "reward", "arrived", "obs", "final_obs"):
        trial = car()
        trial[name].flat[-1] = 0
        with pytest.raises(AssertionError):
            audit_car(trial)


def test_reference_and_saturation_are_separate():
    raw = np.array([[-3.0], [0.5], [1.0], [2.0]], np.float32)
    assert action_error("car-ppo", raw, np.clip(raw, -1, 1)) == 0.0
    assert action_error("car-ars", raw, np.tanh(raw)) < 1e-6
    with pytest.raises(AssertionError):
        action_error("pointmass", raw, np.clip(raw, -1, 1))
    with pytest.raises(AssertionError):
        action_error("hopper", raw, np.full_like(raw, np.nan))


def test_point_entry_at_reset_counts_in_arrival_but_not_occupancy():
    state = np.array([[0.001, 0, 0, 0], [0.03, 0, 0, 0], [0.01, 0, 0, 0]])
    trial = {
        "state": state,
        "dt": 0.02,
        "cap": 2,
        "action": np.array([[0, 0], [1, 0]]),
        "obs": state[:-1].astype(np.float32),
        "final_obs": state[-1].astype(np.float32),
        # One margin outside the target earns 0.1. Inside, one motor at full
        # effort and one at rest reduce the reward by 0.1.
        "reward": np.array([0.1, 0.9]),
        "arrived": np.array([True, False, True]),
        "fell": np.zeros(3, bool),
    }
    row = {
        "steps": 2,
        "arrived": True,
        "first": 0,
        "cap": True,
        "fell": False,
        "speed": 0.225,
        "in_target": 0.5,
        "closest": 0.001,
        "crossed": False,
    }
    row["return"] = 1.0
    audit_outcome("pointmass", trial, row)
    with pytest.raises(AssertionError):
        audit_outcome("pointmass", {**trial, "reward": trial["reward"][::-1]}, row)
    with pytest.raises(AssertionError):
        audit_outcome("pointmass", {**trial, "obs": trial["obs"][:, ::-1]}, row)
    for name, invalid in (
        ("arrived", False),
        ("first", 2),
        ("in_target", 2 / 3),
        ("speed", 0.1),
        ("steps", 1),
    ):
        with pytest.raises(AssertionError):
            audit_outcome("pointmass", trial, {**row, name: invalid})
