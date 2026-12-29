"""Check causal alignment and random controls with a deterministic analytical toy controller."""

import numpy as np
import torch

from transfer.actor import Actor
from transfer.edits import Arm, arms, checkpoints, direction, edit
from transfer.rollout import collect
from transfer.tasks import Step


class Sim:
    key = "car-ars"
    width = 2
    cap = 15
    dt = 1
    motors = 1

    def reset(self, seed):
        self.t = 0
        self.x = 0.0
        return self.state()

    def state(self):
        return np.array([self.x, (-1.0) ** self.t])

    def snapshot(self):
        return self.t, self.x

    def restore(self, saved):
        self.t, self.x = saved

    def step(self, a):
        self.t += 1
        self.x += float(a[0])
        return Step(self.state(), self.state(), 0.0, False, False, self.t == self.cap)


def test_toy_full_counterfactual():
    params = [
        (torch.tensor([[0.0, 1.0], [0.0, -1.0]]), torch.zeros(2)),
        (torch.tensor([[1.0, -1.0]]), torch.zeros(1)),
    ]
    a = Actor("car-ars", params, None)
    e = Sim()
    record = collect(e, a, "discovery", 0, "actor")
    anchors = checkpoints(e, record, [2, 7])
    h = record["h0"]
    stats = [{"mean": h.mean(0), "low": h.min(0), "high": h.max(0)}]
    labels = list(arms(a.widths, []))
    r = direction(e, a, record, labels, anchors[0], 2, 7, stats, 42)
    assert r["action"].shape == (len(labels), 1)
    assert r["path"].shape == (len(labels), 6, 2)
    assert r["steps"][0] == 13
    assert np.array_equal(r["path"][0], record["state"][2:8])
    for j, item in enumerate(labels):
        if item.name == "swap":
            assert r["projection"][j] > 0
        if item.name == "random":
            assert abs(r["realized"][j] - 1) < 1e-6
        if item.name == "whole":
            assert np.array_equal(r["action"][j], record["action"][7])


def test_candidate_peers_get_full_swaps_and_random_draws_are_matched():
    chosen = [{"layer": 0, "unit": 0, "peers": list(range(1, 9))}]
    labels = list(arms([10], chosen))
    assert sum(a.name == "random" and a.unit == 0 for a in labels) == 8
    assert sum(a.name == "swap" and a.long for a in labels) == 9
    h = np.array([0.0, 2.0, 0.5], dtype=np.float32)
    for name in ("swap", "random", "mean", "zero"):
        hidden, requested = edit(Arm(name, 0, 1), h, h, np.zeros_like(h), np.random.default_rng(42))
        if name in ("swap", "random"):
            np.testing.assert_array_equal(hidden, h)
            assert requested == 0
        else:
            assert hidden[1] == 0 and requested == 2
