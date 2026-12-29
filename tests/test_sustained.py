"""Tests for causal motion screening on synthetic data and a toy policy only."""

import numpy as np
import pytest

from sustained.design import HOLD, WIDTH, check_seeds, levels, median_id, outcome, pick, seeds
from sustained.simulate import branch, intervention
from sustained.statistics import estimate


def test_equal_trip_weight_and_quiet_units():
    x = np.zeros((1001, 4, 256), np.float32)
    x[:5, 0, 0] = 1
    x[-1, 0, 0] = 7
    a = levels(x, np.r_[np.zeros(1000), 1])
    assert a["level"].shape == (1024, 3)
    np.testing.assert_equal(a["level"][0], [0, 7, 7])
    np.testing.assert_equal(a["level"][1], 0)
    assert a["positive"][0] == pytest.approx(0.5025)
    assert a["rms"][0, 0] == pytest.approx(np.sqrt(24.5025))


def test_heading_and_unwrapped_yaw():
    """The target is north, positive lateral displacement points west."""
    path = np.zeros((HOLD + 1, 29))
    path[-1, :2] = [-2, 5]
    theta = np.radians(np.linspace(155, 555, len(path)))
    path[:, 3] = np.cos(theta / 2)
    path[:, 6] = np.sin(theta / 2)
    np.testing.assert_allclose(outcome(path, np.array([0.0, 1.0]))[:3], [2, 400, -5])
    assert outcome(path, np.array([0.0, 1.0]))[3] == 1
    path[10, 3:7] = [0, 1, 0, 0]
    assert outcome(path, np.array([0.0, 1.0]))[3] == 0


def test_distinct_reliable_candidates_and_median():
    metrics = np.zeros((16, 1024, 3, 3))
    ok = np.ones(metrics.shape[:-1], bool)
    metrics[:, 8, 2, :] = [1, -30, 3]
    metrics[:, 9, 1, 1] = -25
    metrics[:, 7, 0, 2] = 2
    metrics[:, 0, 0, 0] = 25
    ok[0, 0, 0] = False
    c = pick(metrics, ok, levels(np.zeros((1, 4, 256)), np.array([0])))
    assert [r["index"] for r in c] == [8, 9, 7]
    assert [r["sign"] for r in c] == [1, -1, 1]
    assert [r["level_id"] for r in c] == [2, 1, 0]
    for r in c:
        assert len(set(r["peers"])) == 8 and r["index"] not in r["peers"]
        assert all(x // WIDTH == r["index"] // WIDTH for x in r["peers"])
    assert median_id([15.0, 9.0, 5.0, 1.0]) == 1


def test_random_seed_disjointness_and_bounds():
    check_seeds()
    assert len({seeds(1, i)[0] for i in range(128)}) == 128
    c = estimate(np.ones(128), 1)
    assert c["lower"] == 1 and c["ci"] == [1, 1]
    assert estimate(np.zeros(128), 1)["lower"] == 0


def test_decision_depends_on_both_controls_and_health():
    """A positive signed shift alone never earns a supported manipulation."""
    from sustained.statistics import evaluate

    chosen = [{"name": "sideways", "sign": -1, "diagnostic": False}]
    arms = ["original", "0_sham", "0_full", "0_pulse", "0_half"]
    arms.extend(f"0_{kind}{i}" for kind in ("peer", "random") for i in range(8))
    shape = (128, len(arms))
    fields = (
        "arrival",
        "stable",
        "outside",
        "health_faults",
        "steps",
        "rms",
        "distance",
        "at_distance",
    )
    data = {k: np.ones(shape) for k in fields}
    data.update(names=np.array(arms), pose=np.zeros((*shape, 3)))
    data["pose"][:, 2, 0] = -1

    def result():
        return evaluate("replicate", data, chosen)["outcomes"][0]

    assert result()["passed"] and result()["illustration"] == 0
    data["pose"][:, -8:, 0] = -1
    assert not result()["passed"]
    data["pose"][:, -8:, 0] = 0
    data["stable"][:13, 2] = 0
    assert not result()["passed"]
    data["stable"][:13, 2] = 1
    data["pose"][:, 5:13, 0] = -1
    assert not result()["passed"]


def test_patch_changes_only_one_coordinate_and_matches_control_norm():
    original = np.arange(256, dtype=np.float32) / 256
    axis = np.full(256, 1 / 16)
    changed = intervention(original, 8, 2.0, 0.5, None, None)
    assert changed[8] == pytest.approx((2.0 + original[8]) / 2)
    assert (changed != original).sum() == 1
    random = intervention(original, 8, 0.0, 1.0, axis, -1.25)
    assert np.linalg.norm(random - original) == pytest.approx(1.25)
    assert np.any(random < 0)
    np.testing.assert_equal(original, np.arange(256) / 256)


def test_close_loop_holds_then_releases_and_can_stop_early():
    """Step uses the command as a displacement. Policy sees the new state each step."""

    class Actor:
        def forward(self, obs, patch=None):
            h = np.array([obs[0] + 1] + [0] * 255, dtype=np.float32)
            if patch:
                h = patch[1](h)
            return np.repeat(h[0], 8), None, None

    class Body:
        def __init__(self):
            from types import SimpleNamespace

            self.env = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(15), qvel=np.zeros(14)))
            self.env.data.qpos[3] = 1

        def restore(self, start):
            self.n = 0
            self.env.data.qpos[0] = start
            return np.array([start])

        def step(self, action):
            self.n += 1
            q = self.env.data.qpos
            q[0] += action[0]
            return np.array([q[0]]), 0, {"healthy": True, "hit": self.n == HOLD + 1}

    result = branch(Actor(), Body(), 0, 0, 2.0, HOLD + 5)
    assert len(result["actions"]) == HOLD + 1
    assert result["hit"] and len(result["state"]) == HOLD + 2
    assert result["actions"][-1, 0] == 2 * HOLD + 1
    np.testing.assert_equal(result["actions"][:HOLD], 2.0)
    np.testing.assert_equal(result["dose"][:3], [1.0, -1.0, -3.0])
