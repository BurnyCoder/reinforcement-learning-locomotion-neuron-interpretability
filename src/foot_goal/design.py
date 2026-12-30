"""Frozen inputs and arms for reports/foot-goal-protocol.md."""

import hashlib
from pathlib import Path

import numpy as np

from locomotion import runtime
from locomotion.steering import PHASES
from posture.run import binding
from posture.selection import ROOT as PREVIOUS
from posture.selection import streams
from sustained.design import COUNTS, MASTER, WIDTH, seeds

ROOT = Path("results/foot-goal")
AXES = np.array([[1.0, 0.0], [0.0, -1.0]])
SPLIT, COUNT = 8, 64


def arms():
    """Order defines the treatment, its lower dose and the two control families."""
    return ["original", "sham", "full", "maximum"] + [
        f"{name}{k}" for name in ("peer", "random") for k in range(8)
    ]


def resets():
    """Reject collisions with the earlier natural, swap and two hold experiments."""
    used = {runtime.seed(k, i) for k, n in runtime.COUNT.items() for i in range(n)}
    for code, n in PHASES.values():
        for i in range(n):
            used.add(int(np.random.SeedSequence([MASTER, code, i]).spawn(1)[0].generate_state(1)[0]))
    used.update(seeds(s, i)[0] for s, n in enumerate(COUNTS.values()) for i in range(n))
    used.update(r[0] for group in streams().values() for r in group)
    fresh = [seeds(SPLIT, i) for i in range(COUNT)]
    body = {r[0] for r in fresh}
    if len(body) != COUNT or body & used:
        raise ValueError("Body reset collision")
    return fresh


def vectors(index):
    """Use one set of isotropic unit vectors for the four cells of each body."""
    rng = np.random.default_rng([MASTER, 901, SPLIT, index, 101])
    draws = rng.standard_normal((8, WIDTH))
    return draws / np.linalg.norm(draws, axis=1, keepdims=True)


def record(index):
    return ROOT / "bodies" / f"{index:03d}.npz"


def inputs():
    """Carry through the previous lock, including the discovery levels and environment."""
    frozen = PREVIOUS / "freeze.json"
    old = runtime.read(frozen)
    if old["source"] != binding():
        raise ValueError("Earlier actor, conditions or calibration data changed")
    with np.load(PREVIOUS / "levels.npz", allow_pickle=False) as data:
        stats = dict(data)
    (c,) = [v for v in old["chosen"] if v["name"] == "foot"]
    if (
        (c["index"], c["feature"], c["level_id"]) != (421, 1, 3)
        or c["value"] != float(stats["level"][421, 3])
        or len(set(c["peers"])) != 8
        or any(p // WIDTH != 1 or p == 421 for p in c["peers"])
    ):
        raise ValueError("Changed dose or control family")
    fixed = [
        *sorted(Path("src/foot_goal").glob("*.py")),
        Path("scripts/foot_goal.py"),
        Path("reports/foot-goal-protocol.md"),
        frozen,
    ]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in fixed
    }
    return stats, {
        "hashes": hashes,
        "resets": resets(),
        "candidate": c,
        "axes": AXES.tolist(),
        "arms": arms(),
    }
