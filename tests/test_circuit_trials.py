"""Confirm that a suffix retains the recipient clock and that changes invalidate the lock."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from ars_circuit.evaluation import paired, run
from ars_circuit.registry import digest, seed_check, verify_files


class Clock:
    """A deliberately short Gym-like task with no successful arrivals."""

    cap = 9

    def restore(self, snapshot):
        self.t, self.x = snapshot

    def step(self, a):
        self.t += 1
        self.x = np.array([self.x[0] + a[0], 1.0], np.float32)
        return SimpleNamespace(obs=self.x, reward=-1.0, done=self.t >= self.cap, arrived=False)


class Body:
    """Use a signed command that exposes any inversion of recipient and donor."""

    has_unit = True

    def responses(self, obs):
        return np.full(10, obs[1])

    def command(self, obs, edit=None):
        return float(obs[1] if edit is None else edit)


def test_restored_suffix_and_donor_signs():
    a = Body()
    env = Clock()
    x = np.array([0.1, -0.5], np.float32)
    info, actions = run(env, a, 6, x)
    assert info == {"steps": 3, "hit": False, "score": -3.0}
    assert actions.tolist() == [-0.5, 1.0, 1.0]
    info, actions = run(env, a, 6, x, 0.0)
    assert actions.tolist() == [0.0, 0.0, 0.0]
    d = {"obs": np.array([[0.1, 0.5], [0.1, -0.5]]), "action": np.array([[0.5], [-0.5]])}
    d["state"] = d["obs"].copy()
    p, traces = paired(env, a, d, [0, 1])
    assert p["projection"] == [1.0, 1.0] and p["delay"] == [0, 0]
    assert len(traces) == 4
    a.has_unit = False
    out, _ = paired(env, a, d, [0, 1])
    assert out["projection"] == [0.0, 0.0] and out["delay"] == [0, 0]
    assert paired(env, a, d, [])[0] == {"projection": [], "delay": [], "suffix": []}
    with pytest.raises(ValueError):
        run(env, a, 9, x)


def test_content_bindings_and_collision(tmp_path):
    p = tmp_path / "test.json"
    p.write_bytes(b"[]\r\n")
    sha = hashlib.sha256(b"[]\n").hexdigest()
    assert digest(p) == sha
    verify_files({str(p): sha})
    p.write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        verify_files({str(p): sha})
    with pytest.raises(ValueError):
        seed_check(lambda *args: 0)
    assert len(seed_check()) == 256


def test_reset_preserves_physical_precision_but_observation_is_float32():
    """Gym rounds the initial observation only. Copying that value into physics changes the trip."""
    from ars_circuit.evaluation import measure

    x = np.array([-0.533682019912, 0.0], float)
    assert float(np.float32(x[0])) != x[0]

    class ResetClock(Clock):
        cap = 1

        def step(self, a):
            assert self.x.dtype == np.float64 and self.x[0] == x[0]
            return super().step(a)

    class Eye(Body):
        def command(self, obs, edit=None):
            assert obs.dtype == np.float32
            return super().command(obs, edit)

    d = {
        "obs": x.astype(np.float32)[None, :],
        "state": x[None, :],
        "action": np.zeros((1, 1)),
        "arrived": np.zeros(2, dtype=bool),
        "reward": np.array([-1.0]),
    }
    measure(ResetClock(), Eye(), d, [], original=True, perturb=True)
