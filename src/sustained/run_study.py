"""One foreground phase at a time, with immutable pre-replication inputs."""

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from locomotion.checkpoint import POLICY_SHA256
from locomotion.freeze import canonical_json, fingerprint
from locomotion.runtime import log, read, save_json, save_npz

from .design import COUNTS, ROOT, SAMPLE, check_seeds, levels, seeds
from .experiment import execute, files, initialize, path
from .statistics import combine, evaluate, select


def sources():
    """Fingerprint LF text as committed. The archived training policy has its own digest."""
    names = [
        *Path("src/sustained").glob("*.py"),
        Path("scripts/ant_holds.py"),
        Path("reports/ant-clamp-protocol.md"),
        Path("uv.lock"),
        *(Path("src/locomotion") / f"{n}.py" for n in ("ant", "checkpoint", "runtime", "rules")),
    ]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in sorted(names)
    }
    if fingerprint(SAMPLE) != read(SAMPLE.with_name("summary.json"))["sample_digest"]:
        raise ValueError("Changed original Ant sample")
    return {**hashes, SAMPLE.as_posix(): fingerprint(SAMPLE), "policy": POLICY_SHA256}


def signature(phase, locked):
    """Resume only the same source, inputs and frozen choices."""
    return hashlib.sha256(json.dumps([phase, sources(), locked], sort_keys=True).encode()).hexdigest()


def stamp(file, value):
    """Do not overwrite a different completed record."""
    if file.exists():
        from locomotion.runtime import encode

        if read(file) != json.loads(json.dumps(value, default=encode)):
            raise ValueError(f"Existing output differs at {file}")
    else:
        save_json(file, value)
        canonical_json(file)


def snapshot(stats):
    """Reconstruct every choice from the actual screen, never a case chosen by appearance."""
    summary = read(ROOT / "screen/summary.json")
    if summary["signature"] != signature("screen", None):
        raise ValueError("Screen code or configuration changed")
    for item in files("screen", COUNTS["screen"]):
        p = path(item)
        if fingerprint(p) != summary["hashes"][p.name]:
            raise ValueError("Changed screening record")
    computed = select(stats)
    if computed["candidates"] != summary["candidates"]:
        raise ValueError("Selection could not be reproduced")
    return {
        "sources": sources(),
        "screen": fingerprint(ROOT / "screen/summary.json"),
        "levels": fingerprint(ROOT / "levels.npz"),
        "chosen": summary["candidates"],
        "resets": {k: [seeds(s, i) for i in range(n)] for s, (k, n) in enumerate(COUNTS.items())},
    }


def progress(stage, completed, total):
    """Windows can deny replacement briefly during a read of the progress display."""
    for attempt in range(6):
        try:
            save_json(
                ROOT / "status.json",
                {"phase": stage, "split": "GoalReachAnt holds", "done": completed, "planned": total},
            )
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.025 * 2**attempt)


def run(phase, jobs):
    """All workers finish before any aggregate, selection or uncertainty calculation."""
    check_seeds()
    with np.load(SAMPLE) as f:
        stats = levels(f["h"], f["start"])
    file = ROOT / "levels.npz"
    if file.exists():
        with np.load(file) as saved:
            for k, v in stats.items():
                np.testing.assert_array_equal(saved[k], v)
    else:
        save_npz(file, **stats)
    lock = ROOT / "freeze.json"
    if phase == "freeze":
        if not lock.exists() and any((ROOT / p).exists() for p in ("replicate", "bearings")):
            raise ValueError("Replication predates the lock")
        stamp(lock, snapshot(stats))
        log("Frozen sustained Ant selection " + fingerprint(lock))
        return
    chosen = locked = None
    if phase in ("replicate", "bearings"):
        manifest = read(lock)
        if manifest != snapshot(stats):
            raise ValueError("Frozen screen changed")
        locked = fingerprint(lock)
        chosen = manifest["chosen"]
        if phase == "bearings" and not read(ROOT / "replicate/summary.json")["complete"]:
            raise ValueError("Replication must come first")
    elif lock.exists():
        raise ValueError("Do not rerun discovery after freezing")
    if phase == "screen" and not read(ROOT / "pilot/summary.json")["complete"]:
        raise ValueError("Pilot is required")
    sign = signature(phase, locked)
    tasks = files(phase, COUNTS[phase])
    count = len(tasks)
    progress(phase, 0, count)
    log(f"Ant holds {phase}, {count} tasks, {jobs} requested workers")
    with ProcessPoolExecutor(
        max_workers=min(count, jobs),
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(stats, chosen, sign),
    ) as pool:
        pending = [pool.submit(execute, item) for item in tasks]
        for i, job in enumerate(as_completed(pending), 1):
            name = job.result()
            log(f"Ant holds {phase} {i}/{count} {name}")
            progress(phase, i, count)
    result = {
        "complete": True,
        "phase": phase,
        "signature": sign,
        "hashes": {path(item).name: fingerprint(path(item)) for item in tasks},
    }
    if phase == "screen":
        result.update(select(stats))
        log(str(result["candidates"]))
    elif phase == "pilot":
        result["n"] = count
        result["sham_layers"] = 4
    else:
        data = combine(phase)
        result.update(evaluate(phase, data, chosen))
        result["lock"] = locked
        for row in result["outcomes"]:
            log(str((row["candidate"]["name"], row.get("passed"), row["arms"]["full"]["effect"])))
    stamp(ROOT / phase / "summary.json", result)
    log(f"Verified records for {phase}")
