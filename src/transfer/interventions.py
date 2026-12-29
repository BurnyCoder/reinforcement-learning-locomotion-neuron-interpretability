"""Run one stage of same-trip interventions, including explicit unmatched records.

Use independent simulation processes. Results depend on the assigned trip
and two random streams, never on a worker ID or the order of completion.
"""

import atexit
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from locomotion.freeze import fingerprint
from locomotion.rules import statistics
from locomotion.runtime import log, read, save_json, save_npz

from .actor import load, stream
from .edits import arms, both
from .matching import pairs
from .outcomes import summarize
from .tasks import make
from .trials import sample, validate_record

BUDGET = {"discovery": 32, "test": 128}


def evaluate(env, actor, trial, path, split, sd, stats, labels, signature):
    """Preserve the denominator, even for trips with no usable match."""
    index = int(trial["index"])
    reset = int(trial["seed"])
    if reset != stream(env.key, split, index):
        raise ValueError("Unexpected reset")
    pair = pairs(env.key, trial["obs"], sd)
    if path.exists():
        with np.load(path) as old:
            if (
                str(old["signature"]) != signature
                or int(old["index"]) != index
                or int(old["reset_seed"]) != reset
                or bool(old["matched"]) != (pair is not None)
                or (pair and old["times"].tolist() != pair["steps"])
            ):
                raise ValueError("Changed paired intervention signature or match")
        return pair is not None
    data = {"index": index, "reset_seed": reset, "signature": signature, "matched": pair is not None}
    if pair:
        steps = pair["steps"]
        seeds = [stream(env.key, split, index, 420 + j) for j in (0, 1)]
        data.update(both(env, actor, trial, labels, steps, stats, seeds))
        data.update(
            dt=env.dt,
            times=steps,
            distance=pair["distance"],
            eligible=pair["eligible"],
            seeds=seeds,
            obs=trial["obs"][steps],
            hidden=np.concatenate([trial[f"h{i}"][steps] for i in range(len(actor.widths))], axis=1),
        )
    save_npz(path, **data)
    return pair is not None


def _setup(root, key, split, sd, stats, labels, signature):
    """Initialize the correct legacy library only once per spawned worker."""
    global _worker
    torch.set_num_threads(1)
    env = make(key)
    atexit.register(env.close)
    actor, _ = load(key)
    _worker = root, env, actor, split, sd, stats, labels, signature


def _one(spec):
    """Verify the unmodified trial before loading any action or hidden vector."""
    index, expected = spec
    root, env, actor, split, sd, stats, labels, signature = _worker
    path = root / split / f"actor/{index:04d}.npz"
    if fingerprint(path) != expected:
        raise ValueError("Source trial changed")
    with np.load(path) as f:
        trial = dict(f)
    validate_record(trial, env.key, split, index, "actor", actor.widths)
    target = root / "edits" / split / f"start_{index:03d}.npz"
    matched = evaluate(env, actor, trial, target, split, sd, stats, labels, signature)
    return index, matched, fingerprint(target)


@threadpool_limits.wrap(limits=1)
def run(root, key, split, jobs):
    """Apply the registered matching budget without filling missing resets."""
    count = BUDGET[split]
    selected = []
    discovery_support = True
    if split == "test":
        from .lock import verify

        verify(root)
        discovery = read(root / "edits/discovery/summary.json")
        selected = discovery["candidates"]
        discovery_support = bool(discovery["matched"])
    trials = read(root / split / "summary.json")
    fits = read(root / "rules/summary.json")
    if not (
        trials["complete"]
        and trials["pass"]
        and fits["complete"]
        and fits["actor_verified"]
        and trials["key"] == key == fits["key"]
        and fits["widths"] == trials["widths"]
    ):
        raise ValueError("Missing or incompatible trials and fits")
    widths = trials["widths"]
    data = sample(root, "discovery")
    sd = statistics(data["obs"], data["start"])["std"]
    layers = [read(root / f"rules/layer-{i}.json") for i in range(len(widths))]
    stats = [{k: np.asarray(layer[k]) for k in ("mean", "positive", "low", "high")} for layer in layers]
    labels = list(arms(widths, selected))
    sources = [(i, trials["files"][f"actor/{i:04d}.npz"]) for i in range(count)]
    payload = [key, split, sources, labels, layers, sd.tolist(), selected]
    signature = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    initargs = (root, key, split, sd, stats, labels, signature)
    matched, missing, digests = [], [], {}
    with ProcessPoolExecutor(
        max_workers=jobs, initializer=_setup, initargs=initargs, mp_context=get_context("spawn")
    ) as pool:
        for index, keep, digest in pool.map(_one, sources):
            (matched if keep else missing).append(index)
            digests[f"start_{index:03d}.npz"] = digest
            log(f"{key} steer-{split} {index + 1}/{count} matched={len(matched)}")
            save_json(
                root / "status.json",
                {
                    "phase": f"steer-{split}",
                    "completed": index + 1,
                    "matched": len(matched),
                    "total": count,
                },
            )
    out = root / "edits" / split
    report = {
        "complete": True,
        "key": key,
        "stage": split,
        "widths": widths,
        "planned": count,
        "matched": len(matched),
        "missing": missing,
        "fraction": len(matched) / count,
        "signature": signature,
        "files": digests,
        "arm_count": len(labels),
        "candidates": selected,
        "peers": [],
        "units": [],
    }
    if matched and discovery_support:
        report.update(summarize(root, key, split, matched, widths, stats, selected))
        report["effects_digest"] = fingerprint(out / "per_start.npz")
    else:
        report["reason"] = "No paired observations in discovery or requested phase"
    save_json(out / "summary.json", report)
    log(f"{key} steer-{split} {len(matched)}/{count} matches, {len(report['candidates'])} candidates")
    return report
