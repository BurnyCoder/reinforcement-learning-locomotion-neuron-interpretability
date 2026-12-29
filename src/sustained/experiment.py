"""One independently resumable screen block or paired test reset.

Workers never share an environment. Only one parent stores progress and reduces
the blocks. A lack of movement, early hit or fall never excludes a reset.
"""

import atexit
import os
from pathlib import Path

import numpy as np

from locomotion.runtime import save_npz

from .design import FREE, HOLD, MASTER, ROOT, UNITS, WIDTH
from .simulate import branch, setup, summarize

BLOCK = 64
TOTAL = HOLD + FREE
STATE = {}


def initialize(stats, chosen, signature):
    """Match the pinned CPU actor's one-observation evaluation order."""
    import torch
    from dotenv import load_dotenv

    from locomotion.ant import Actor, Ant

    load_dotenv(".env")
    torch.set_num_threads(1)
    env = Ant()
    atexit.register(env.close)
    actor = Actor.load(Path(os.getenv("MODEL_DIR", "artifacts/models")))
    STATE.update(env=env, actor=actor, stats=stats, chosen=chosen, signature=signature)


def archive(trip, name):
    """Keep the original pose, command and dose arrays for all film arms."""
    return {f"{name}_{field}": v for field, v in trip.items()}


def same(original, sham):
    """Reject any numerical or behavioral change on an identity patch."""
    for name in ("state", "actions", "hit", "healthy"):
        np.testing.assert_array_equal(original[name], sham[name])


def screen(index, block, actor, env, stats):
    """Evaluate every level, sharing a trajectory only for equal clamp values."""
    point, meta = setup(actor, env, 0, index)
    original = branch(actor, env, point, -1, 0, HOLD)
    base = summarize(original, meta["axis"], meta["goal"])
    rows = []
    for neuron in range(block, block + BLOCK):
        cache = {}
        for value in stats["level"][neuron]:
            if float(value) not in cache:
                trial = branch(actor, env, point, neuron, value, HOLD)
                cache[float(value)] = summarize(trial, meta["axis"], meta["goal"])
            rows.append(cache[float(value)])
    arrays = stack(rows)
    arrays.update(
        delta=arrays["pose"] - base["pose"], base=base["pose"], baseline_stable=base["stable"]
    )
    return {**meta, **arrays}


def stack(rows):
    """All arrays use the same explicit order, including repeated random directions."""
    return {k: np.stack([row[k] for row in rows]) for k in rows[0]}


def paired(split, index, actor, env, stats, chosen):
    """All arms in one comparison start with the same pose, solver state and target."""
    point, meta = setup(actor, env, split, index)
    original = branch(actor, env, point, -1, 0, TOTAL)
    saved = archive(original, "original")
    names = ["original"]
    rows = [summarize(original, meta["axis"], meta["goal"])]
    if split == 3:
        # A noncandidate unit per layer verifies the method independently of selection.
        chosen = [
            {"index": i * WIDTH, "level_id": 1, "value": stats["level"][i * WIDTH, 1], "peers": []}
            for i in range(4)
        ]
    for j, c in enumerate(chosen):
        unit = c["index"]
        value = c["value"]

        def add(name, target=unit, level=value, candidate=j, **kwargs):
            trip = branch(actor, env, point, target, level, TOTAL, stats=stats, **kwargs)
            rows.append(summarize(trip, meta["axis"], meta["goal"]))
            names.append(f"{candidate}_{name}")
            return trip

        full = add("full")
        saved.update(archive(full, f"full{j}"))
        if split == 2:
            continue
        same(original, add("sham", fraction=0.0))
        add("pulse", duration=1)
        add("half", fraction=0.5)
        for k, peer in enumerate(c["peers"]):
            add(f"peer{k}", peer, stats["level"][peer, c["level_id"]])
        gen = np.random.default_rng([MASTER, 901, split, index, 100 + j])
        for k in range(8 if split == 1 else 1):
            v = gen.standard_normal(WIDTH)
            v /= np.linalg.norm(v)
            trial = add(f"random{k}", direction=v, tape=full["dose"])
            if k == 0:
                saved.update(archive(trial, f"random{j}"))
    return {**meta, **saved, **stack(rows), "names": np.array(names)}


def files(phase, n):
    """Keep an immutable record for each work item, even if execution is interrupted."""
    if phase == "screen":
        return [(phase, i, b) for i in range(n) for b in range(0, UNITS, BLOCK)]
    return [(phase, i, -1) for i in range(n)]


def path(item):
    phase, i, b = item
    return ROOT / phase / (f"{i:03d}_{b:04d}.npz" if b >= 0 else f"{i:03d}.npz")


def execute(item):
    """Resume only identical inputs and an identical protocol."""
    from .design import COUNTS

    target = path(item)
    phase, i, b = item
    if target.exists():
        with np.load(target, allow_pickle=False) as f:
            if str(f["signature"]) != STATE["signature"] or str(f["task"]) != str(item):
                raise ValueError(f"Stale result at {target}")
        return target.name
    args = STATE["actor"], STATE["env"], STATE["stats"]
    if phase == "screen":
        data = screen(i, b, *args)
    else:
        data = paired(list(COUNTS).index(phase), i, *args, STATE["chosen"])
    if any(not np.isfinite(v).all() for k, v in data.items() if k != "names"):
        raise ValueError("Nonfinite intervention")
    save_npz(target, signature=STATE["signature"], task=str(item), **data)
    return target.name
