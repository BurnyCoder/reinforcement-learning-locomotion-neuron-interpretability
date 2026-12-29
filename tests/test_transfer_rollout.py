"""Check control matching, early stops and transfer qualification on an analytical short task."""

import numpy as np
import pytest

from transfer.actor import Trace
from transfer.rollout import collect, compare_controls, subsample, statistics
from transfer.tasks import Step


class Toy:
    key = "car-ars"
    dt = 1
    cap = 50
    motors = 1
    width = 2

    def reset(self, seed):
        self.x = 0.0
        self.t = 0
        return self.state()

    def state(self):
        return np.array([self.x, self.t])

    def step(self, action):
        self.x += float(action[0])
        self.t += 1
        return Step(
            self.state(), self.state(), 1.0, self.x >= 2, False, self.x >= 2 or self.t == self.cap
        )


class Controller:
    key = "car-ars"
    widths = (2,)

    def trace(self, obs):
        return Trace(obs, (obs,), np.ones(1), np.ones(1))

    def resume(self, layer, h):
        return np.ones(1), np.ones(1)


def test_pilot_replay_retains_finals_and_unequal_lengths():
    a = Controller()
    run = collect(Toy(), a, "pilot", 0, "actor", reference=a)
    assert run["obs"].shape == (2, 2) and run["state"].shape == (3, 2)
    assert run["h0"].shape == (2, 2) and run["raw"].shape == (2, 1)
    assert run["arrived"].tolist() == [False, False, True]
    summary = statistics("car-ars", run)
    assert summary["first"] == 2 and summary["steps"] == 2 and summary["return"] == 2
    assert summary["speed"] == 1 and summary["arrived"] and not summary["fell"]
    still = collect(Toy(), a, "pilot", 0, "zero")
    assert len(still["action"]) == 50 and "h0" not in still
    assert run["seed"] == still["seed"]
    control = statistics("car-ars", still)
    assert control["first"] is None
    d = compare_controls("car-ars", {"actor": [summary], "zero": [control], "random": [control]})
    assert d["pass"] and d["metric"] == "arrived"
    assert d["zero"]["ci"] == [1, 1]
    with pytest.raises(ValueError):
        compare_controls(
            "car-ars", {"actor": [summary], "zero": [{**control, "seed": 3}], "random": [control]}
        )
    with pytest.raises(ValueError):
        collect(Toy(), a, "test", 0, "random")


def test_sample_does_not_add_terminal_state_or_replicate_rows():
    for length in (1, 5, 32, 33, 999):
        selected = subsample(length)
        assert selected[0] == 0 and selected[-1] == length - 1
        assert np.all(np.diff(selected) > 0) and len(selected) == min(32, length)
    with pytest.raises(ValueError):
        subsample(0)


def test_point_mass_first_entry_and_time_in_region_are_distinct():
    run = collect(Toy(), Controller(), "pilot", 1, "actor")
    run["arrived"] = np.array([True, False, True])
    run["state"] = np.array([[0.01, 0, 0, 0], [0.03, 0, 0, 0], [-0.012, 0, 0, 0]])
    row = statistics("pointmass", run)
    assert row["first"] == 0 and row["arrived"]
    assert row["in_target"] == 0.5 and row["closest"] == 0.01
    assert row["crossed"]
