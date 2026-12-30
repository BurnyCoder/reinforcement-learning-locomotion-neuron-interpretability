"""Confirm that a suffix retains the recipient clock and that changes invalidate the lock."""

from types import SimpleNamespace
import hashlib

import numpy as np
import pytest

from ars_circuit.evaluation import run, paired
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
