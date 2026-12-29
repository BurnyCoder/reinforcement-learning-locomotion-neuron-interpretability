"""Run closed-loop Ant interventions without changing the existing experiment or actor.

Each worker owns one MuJoCo instance. Every branch starts at the same saved
solver state and ends at the earlier of first arrival and the recording limit.
"""

import numpy as np

from locomotion.runtime import save_npz
from sustained.design import FREE, HOLD, MASTER, UNITS, WARM, WIDTH, seeds
from sustained.experiment import BLOCK, STATE, archive, same, stack
from sustained.simulate import branch, setup, state

from .geometry import describe, inspect_geometry
from .selection import ROOT, SPLITS


def entries(phase):
    """Split only the full scan into blocks. Keep a replication start together."""
    count = SPLITS[phase][1]
    blocks = range(0, UNITS, BLOCK) if phase == "screen" else (-1,)
    return [(phase, i, b) for i in range(count) for b in blocks]


def path(item):
    phase, i, b = item
    return ROOT / phase / (f"{i:03d}_{b:04d}.npz" if b >= 0 else f"{i:03d}.npz")


def start(actor, env, split, i):
    """Reuse the original limited-sector setup except for the full circle diagnostic."""
    if split != 7:
        return setup(actor, env, split, i)
    reset = seeds(split, i)
    env.reset(*reset)
    a = np.random.default_rng([MASTER, 901, split, i, 1]).uniform(-np.pi, np.pi)
    axis = np.array([np.cos(a), np.sin(a)])
    obs = env.set_goal(env.xy + 9 * axis)
    warm = [state(env)]
    actions = []
    for _ in range(WARM):
        u = actor.forward(obs)[0]
        obs, _, info = env.step(u)
        if info["hit"]:
            raise ValueError("Unexpected early arrival")
        actions.append(u)
        warm.append(state(env))
    return env.snapshot(), {
        "reset": np.array(reset),
        "axis": axis,
        "goal": env.goal.copy(),
        "warm": np.stack(warm),
        "warm_actions": np.stack(actions),
    }


def screen(actor, env, stats, index, block):
    """Store the complete effect surface, including repeated levels and failed postures."""
    saved, meta = start(actor, env, 5, index)
    original = branch(actor, env, saved, -1, 0, HOLD)
    base = describe(original, meta["axis"])
    rows = []
    for i in range(block, block + BLOCK):
        cache = {}
        for value in stats["level"][i]:
            if float(value) not in cache:
                trial = branch(actor, env, saved, i, value, HOLD, stats=stats)
                cache[float(value)] = describe(trial, meta["axis"])
            rows.append(cache[float(value)])
    return {**meta, **stack(rows), "base": base["motion"], "original_stable": base["stable"]}


def paired(actor, env, stats, chosen, split, index):
    """Save every tested pose during the hold and complete paths for all movie arms."""
    snapshot, meta = start(actor, env, split, index)
    total = HOLD + FREE
    rows = []
    names = []
    compact = []
    saved = {}

    def one(name, i=-1, v=0, *, record=None, **options):
        """Keep zero padding distinct from normalized terminal poses and elapsed decisions."""
        trip = branch(actor, env, snapshot, i, v, total, stats=stats if i >= 0 else None, **options)
        np.testing.assert_array_equal(trip["state"][0], meta["warm"][-1])
        names.append(name)
        rows.append(describe(trip, meta["axis"]))
        n = len(trip["actions"])
        commands = np.zeros((total, 8), np.float32)
        commands[:n] = trip["actions"]
        q = trip["state"][1 : HOLD + 1, :15]
        positions = np.pad(q, ((0, HOLD - len(q)), (0, 0)), mode="edge")
        compact.append(
            {
                "qpos": positions,
                "commands": commands,
                "edit": trip["dose"],
                "length": trip["magnitude"],
                "response": trip["original"],
                "off_support": trip["outside"],
            }
        )
        if record:
            saved.update(archive(trip, record))
        return trip

    original = one("original", record="original")
    if split == 4:
        # Identity reinsertion is exact, both at the motors and after the full recovery.
        for layer in range(4):
            sham = one(f"sham{layer}", WIDTH * layer, 0, fraction=0)
            same(original, sham)
        saved["geometry_error"] = inspect_geometry(env.env.model, original["state"])
    else:
        for j, c in enumerate(chosen):
            i, value = c["index"], c["value"]
            full = one(f"{j}_full", i, value, record=f"full{j}")
            if split == 7:
                continue
            same(original, one(f"{j}_sham", i, value, fraction=0))
            one(f"{j}_pulse", i, value, duration=1)
            one(f"{j}_half", i, value, fraction=0.5)
            for k, peer in enumerate(c["peers"]):
                one(f"{j}_peer{k}", peer, stats["level"][peer, c["level_id"]])
            gen = np.random.default_rng([MASTER, 901, split, index, 100 + j])
            for k in range(8):
                vector = gen.standard_normal(WIDTH)
                vector /= np.linalg.norm(vector)
                one(
                    f"{j}_random{k}",
                    i,
                    value,
                    direction=vector,
                    tape=full["dose"],
                    record=f"random{j}" if not k else None,
                )
    return {**meta, **saved, **stack(rows), **stack(compact), "names": np.array(names)}


def execute(item):
    """Only reuse an interrupted run when the complete signature agrees."""
    out = path(item)
    phase, index, b = item
    signature = STATE["signature"]
    if out.exists():
        with np.load(out, allow_pickle=False) as f:
            if str(f["signature"]) != signature or str(f["task"]) != str(item):
                raise ValueError(f"Stale recording {out}")
        return out.name
    args = STATE["actor"], STATE["env"], STATE["stats"]
    if phase == "screen":
        data = screen(*args, index, b)
    else:
        data = paired(*args, STATE["chosen"], SPLITS[phase][0], index)
    if any(not np.isfinite(v).all() for k, v in data.items() if k != "names"):
        raise ValueError("Nonfinite trajectory")
    save_npz(out, task=str(item), signature=signature, **data)
    return out.name
