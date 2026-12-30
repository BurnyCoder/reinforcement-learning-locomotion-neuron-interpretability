"""Run one whole reset per worker and preserve controllers, matched decisions and motion together."""

import atexit
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from locomotion.runtime import COUNT, log, save_json, save_npz
from transfer.actor import load
from transfer.matching import pairs
from transfer.rollout import collect, replay
from transfer.tasks import make

from .evaluation import measure
from .model import Controller
from .paths import aggregate, edges, peers
from .registry import KEY, ROOT, original


def initialize(rules, configs, choice):
    """Keep the original single-row arithmetic and a separate simulator in each process."""
    global env, actor, policies, perturb
    torch.set_num_threads(1)
    env = make(KEY)
    atexit.register(env.close)
    actor, _ = load(KEY)
    policies = {k: Controller(actor, rules, cfg) for k, cfg in configs.items()}
    perturb = {"original", choice} if choice else set()


def verify_trace(actor, trip):
    """The original calculation is an exact upper reference only after all targets agree."""
    for i, obs in enumerate(trip["obs"]):
        a = actor.trace(obs)
        for key, value in (
            ("h0", a.hidden[0]),
            ("scaled", a.scaled),
            ("raw", a.raw),
            ("action", a.action),
        ):
            if not np.array_equal(trip[key][i], value):
                raise ValueError(f"Original {key} mismatch in trip {trip['index']} at {i}")


def single(split, index):
    """Write all arms to one archive for this reset, never excluding unsuccessful trips."""
    trial = collect(env, actor, split, index, "actor") if split == "circuit" else original(split, index)
    if env.cap != int(trial["cap"]):
        raise ValueError("Reference horizon changed")
    replay(env, trial)
    verify_trace(actor, trial)
    matched = pairs(KEY, trial["obs"], None)
    times = matched["steps"] if matched is not None else []
    arrays = dict(trial) if split == "circuit" else {}
    output = {
        "index": index,
        "seed": int(trial["seed"]),
        "matched": matched,
        "steps": len(trial["obs"]),
        "arms": {},
    }
    if times:
        a, b = trial["obs"][times]
        directions = [edges(actor, a, b), edges(actor, b, a)]
        output["paths"] = {k: np.stack([r[k] for r in directions]) for k in directions[0]}
        for k, values in output["paths"].items():
            arrays[f"path_{k}"] = values
    for name, p in policies.items():
        row, trace = measure(env, p, trial, times, original=name == "original", perturb=name in perturb)
        arrays.update({f"{name}_{k}": a for k, a in trace.items()})
        output["arms"][name] = row
    save_npz(ROOT / split / f"{index:04d}.npz", **arrays)
    return output


def schedule(split, actor, jobs, rules=(), configs=None, choice=None):
    """Ordered map means worker count cannot change aggregation or selection."""
    n = COUNT[split]
    rows = []
    values = []
    save_json(ROOT / "status.json", {"phase": split, "done": 0, "planned": n})
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(rules, configs or {}, choice),
    ) as pool:
        for i, row in enumerate(pool.map(single, [split] * n, range(n))):
            if row["index"] != i:
                raise ValueError("Missing or repeated trial")
            if "paths" in row:
                values.append(row.pop("paths"))
            rows.append(row)
            save_json(ROOT / "status.json", {"phase": split, "done": i + 1, "planned": n})
            if (i + 1) % 8 == 0 or i == 0:
                log(f"ARS {split} completed {i + 1}/{n}, with {len(values)} matched pairs")
    paths = aggregate(values, split, peers(actor))
    save_json(ROOT / split / "trials.json", rows)
    save_json(ROOT / split / "paths.json", paths)
    return rows
