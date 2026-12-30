"""Two retrospective Ant snapshots, following docs/video-evidence.md.

Preserve each real endpoint, even if a panel finishes early. All gaps below
are in the physical coordinate displayed, independent of the test direction.
"""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from posture.geometry import signals
from sustained.design import HOLD, WARM

from .hold_movie import series

# The vector at t is the state after t commands. See src/sustained/simulate.py.
RELEASE = WARM + HOLD
AFTER = RELEASE + 5
PATH = {"sideways": 0, "left": 0, "rotation": 1, "delay": 2}
POSTURE = {"foot": 1, "crouch": 5, "lean": 6, "spring": 8, "hip": 9, "inversion": 13}


def snapshots(poses, axis, name):
    """Use both actual observations, one or neither. Never extend a terminal pose."""
    steps = [i for i in (RELEASE, AFTER) if i < len(poses)]
    if not steps:
        return [None, None]
    if name in PATH:
        # Keep every preceding sample so turns crossing ±180° unwrap correctly.
        values = series(poses[: AFTER + 1], axis)[steps, PATH[name]]
    else:
        values = signals(poses[steps], axis)[:, POSTURE[name]]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite physical measurement at release")
    if name in ("delay", "crouch"):
        # The protocols scored lost distance and negative height.
        values = -values
    return values.tolist() + [None] * (2 - len(steps))


def summarize(arms, index):
    """One paired change per start. Purple may finish early without excluding a pair."""
    pairs = np.asarray([[a[0], a[-1]] for a in arms], dtype=float)
    pairs = pairs[np.isfinite(pairs).all(axis=(1, 2))]
    n = len(pairs)
    if not n:
        raise ValueError("No matching observations after release")
    gap = pairs[:, 1] - pairs[:, 0]
    change = gap[:, 1] - gap[:, 0]
    ci = None
    if np.ptp(change) > 0:
        # https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.choice.html
        rng = np.random.default_rng([20261230, 38, index])
        means = rng.choice(change, (10000, n), replace=True).mean(axis=1)
        ci = np.quantile(means, [0.025, 0.975]).tolist()
    return {
        "n": n,
        "total": len(arms),
        "gap": gap.mean(axis=0).tolist(),
        "change": float(change.mean()),
        "ci": ci,
    }


def read_start(path, candidates, replicate):
    """Match the stored slot to its original neuron, never the film's presentation rank."""
    with np.load(path, allow_pickle=False) as raw:
        warm, axis = raw["warm"], raw["axis"]
        if len(warm) != WARM + 1 or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError("Unexpected shared trajectory or bearing")

        def history(key):
            state = raw[key + "_state"]
            if not np.array_equal(warm[-1], state[0]) or len(state) != 1 + len(raw[key + "_actions"]):
                raise ValueError("Inconsistent warmup or count of recorded decisions")
            if WARM + len(state) <= AFTER and not raw[key + "_hit"]:
                raise ValueError("Missing frames without a recorded arrival")
            return np.vstack([warm[:-1], state[: AFTER - WARM + 1]])

        original = history("original")
        for slot, c in enumerate(candidates):
            arms = [original, history(f"full{slot}")]
            if replicate:
                arms.insert(1, history(f"random{slot}"))
            yield [snapshots(q, axis, c["name"]) for q in arms]


def attach(root, study):
    """Add observations to the in-memory film records. All trial files remain unchanged."""
    clips = study["movies"]
    for phase in ("replicate", "bearings"):
        folder = root / phase
        hashes = read(folder / "summary.json")["hashes"]
        candidates = [r["candidate"] for r in study[phase]["outcomes"]]
        for c, clip in zip(candidates, clips, strict=True):
            if (clip["index"], clip["name"], clip["still"]) != (
                c["index"],
                "ant-" + c["name"],
                RELEASE,
            ):
                raise ValueError("Release measurements do not match the movie")
            if c.get("feature") is not None and c["feature"] != POSTURE.get(
                c["name"], PATH.get(c["name"])
            ):
                raise ValueError("Measurement does not match the original feature")
            clip.setdefault("release", {})[phase] = []
        for i in range(study[phase]["n"]):
            path = folder / f"{i:03}.npz"
            if fingerprint(path) != hashes[path.name]:
                raise ValueError("Release measurements come from a changed trial")
            for clip, values in zip(
                clips, read_start(path, candidates, phase == "replicate"), strict=True
            ):
                clip["release"][phase].append(values)
    for clip in clips:
        record = clip["release"]
        record["summary"] = summarize(record["replicate"], clip["index"])
        film = record["replicate"][clip["start"]]
        for ends, values in zip(clip["decisions"], film, strict=True):
            if [x is not None for x in values] != [ends >= RELEASE, ends >= AFTER]:
                raise ValueError("Release snapshots disagree with the film clock")
