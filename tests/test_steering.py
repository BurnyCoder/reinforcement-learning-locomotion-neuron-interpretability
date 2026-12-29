"""Independent H3 checks using a toy actor and a deterministic planar integrator."""

import json

import numpy as np
import pytest

from locomotion import steering


class ToyActor:
    """Expose the signed goal components as nonnegative activations at every layer."""

    def forward(self, obs, *, patch=None):
        x, y = obs[-2:]
        h = np.maximum(0, np.array([x, y, -x, -y] * 3))
        layers = []
        for layer in range(2):
            if patch and layer == patch[0]:
                h = patch[1](h.copy())
            layers.append(h)
        raw = np.r_[h[:2] - h[2:4], np.zeros(6)]
        return np.tanh(raw), np.stack(layers), raw


class ToyEnv:
    """A fast test double with the Ant adapter's snapshot, goal and step interface."""

    def reset(self, body_seed, goal_seed):
        self.xy = np.random.default_rng(body_seed).uniform(-0.2, 0.2, 2)
        return self.set_goal(np.zeros(2))

    def set_goal(self, goal):
        self.goal = goal.copy()
        return np.r_[1, 1, np.zeros(25), self.goal - self.xy]

    def snapshot(self):
        return self.xy.copy(), self.goal.copy()

    def restore(self, state):
        self.xy = state[0].copy()
        return self.set_goal(state[1])

    def step(self, action):
        self.xy += 0.1 * action[:2]
        hit = np.linalg.norm(self.goal - self.xy) <= 0.2
        return self.set_goal(self.goal), 0.0, {"hit": hit, "healthy": True}


def test_symmetric_goals_and_signed_axis():
    """Goal geometry is relative to the starting position, even off the origin."""
    origin = np.array([2.0, -4.0])
    goals = steering.paired_goals(origin, 0.0)
    offsets = goals - origin
    np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), 5.0)
    assert abs(offsets[0] @ offsets[1]) < 1e-12
    assert steering.shift(goals[1], goals[0], goals) == pytest.approx(np.sqrt(50))
    assert steering.shift(goals[1], goals[0], goals[::-1]) == pytest.approx(-np.sqrt(50))


def test_matching_excludes_self_and_has_stable_ties():
    """All zero-change matches are eligible, and ties follow the unit index."""
    peers = steering.match_peers(2, np.ones(12), np.zeros(12))
    assert list(peers) == [0, 1, 3, 4, 5, 6, 7, 8]


def test_bootstrap_retains_zero_pairs_and_rejects_null():
    """The familywise criterion requires every contrast to pass on paired starts."""
    effects = np.ones((128, 4))
    effects[:, -1] = 0
    effects[::2, 0] = 0
    intervals = steering.bounds(effects)
    assert intervals[0]["mean"] == pytest.approx(0.5)
    assert intervals[0]["nonzero"] == 64
    assert intervals[0]["lower"] < intervals[0]["ci95"][0]
    assert intervals[-1]["lower"] == 0
    assert not all(item["lower"] > 0 for item in intervals)


def test_pilot_replay_and_resume(tmp_path):
    """A whole-goal control must move toward the donor, with no change in a sham."""
    out = tmp_path / "steering" / "pilot"
    steering.run(ToyActor(), ToyEnv(), out, "pilot", limit=1)
    file = out / "start_000.npz"
    stamp = file.stat().st_mtime_ns
    with np.load(file) as data:
        assert np.all(data["d5"][:, data["arm"] == "sham"] == 0)
        assert np.all(data["d5"][:, data["arm"] == "whole"] > 0)
        assert np.all(data["d5"][:, data["arm"] == "goal"] > 0)
        swaps = data["arm"] == "swap"
        randoms = data["arm"] == "random"
        np.testing.assert_allclose(data["dose"][:, swaps], data["dose"][:, randoms])
        assert data["d5"].shape[0] == 2
    steering.run(ToyActor(), ToyEnv(), out, "pilot")
    assert file.stat().st_mtime_ns == stamp
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verified"] and summary["complete"] and summary["starts"] == 2
    assert not summary["inference_ready"]


def test_prespecified_candidates_required(tmp_path):
    """Opening the steering split without a discovery record must fail."""
    with pytest.raises((FileNotFoundError, ValueError)):
        steering.run(ToyActor(), ToyEnv(), tmp_path / "steering" / "test", "test", limit=1)


def test_candidate_selection_skips_nonpositive_layers():
    """Selection uses only discovery effects and breaks positive ties by unit ID."""
    shifts = np.zeros((3, 2, 24))
    shifts[:, 0, [3, 8]] = 0.1
    records = dict(arm=np.repeat("swap", 24), layer=np.repeat([0, 1], 12),
                   d5=shifts, dose=np.abs(shifts))
    chosen = steering._select(records, {"positive": np.ones((2, 12))})
    assert len(chosen) == 1
    candidate = chosen[0]
    assert (candidate["layer"], candidate["unit"]) == (0, 3)
    assert candidate["discovery_d5"] == pytest.approx(0.05)
    assert len(candidate["null_units"]) == 100
    arms = list(steering._arms(2, 12, "test", chosen))
    assert sum(arm.name == "random" for arm in arms) == 24 + 7
    assert sum(arm.name == "swap" and arm.horizon == 1_000 for arm in arms) == 9


def test_early_hit_is_absorbing():
    """An arrival cannot drift after a simulator changes the goal."""
    env = ToyEnv()
    env.reset(0, 1)
    env.set_goal(env.xy + [0.25, 0.0])
    path, _, count, hit, _, _ = steering._rollout(ToyActor(), env, np.array([1.0, 0.0]), 25)
    assert hit and count == 1
    np.testing.assert_array_equal(path[1], path[25])
