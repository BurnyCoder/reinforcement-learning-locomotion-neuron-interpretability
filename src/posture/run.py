"""Resume only matching inputs and freeze the complete screening evidence before replication."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import log, read, save_npz
from publication.status_read import publish_status
from sustained.design import ROOT as PREVIOUS
from sustained.design import SAMPLE
from sustained.experiment import initialize
from sustained.run_study import sources, stamp

from .analysis import extract, select
from .selection import ORIGINAL, ROOT, SPLITS, sets, streams
from .trials import entries, execute, path


def binding():
    """Record all analysis dependencies without changing the earlier scientific lock."""
    paths = [
        *Path("src/posture").glob("*.py"),
        Path("scripts/ant_posture.py"),
        Path("reports/ant-posture-protocol.md"),
        PREVIOUS / "freeze.json",
        Path("src/locomotion/steering.py"),
    ]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths
    }
    if tuple(x["index"] for x in read(PREVIOUS / "freeze.json")["chosen"]) != ORIGINAL:
        raise ValueError("Earlier candidate list changed")
    return {
        "files": {**sources(), **hashes},
        "resets": streams(),
        "levels": fingerprint(ROOT / "levels.npz"),
    }


def digest(phase, source, lock):
    return hashlib.sha256(json.dumps([phase, source, lock], sort_keys=True).encode()).hexdigest()


def manifest(phase):
    return {path(item).name: fingerprint(path(item)) for item in entries(phase)}


def check(phase, source, lock=None):
    """Verify all per-start records and their binding to the original code and seeds."""
    data = read(ROOT / phase / "summary.json")
    if (
        not data["complete"]
        or data["phase"] != phase
        or data["signature"] != digest(phase, source, lock)
        or data["hashes"] != manifest(phase)
    ):
        raise ValueError("Stale records for " + phase)
    return data


def snapshot(source, stats):
    check("pilot", source)
    screen = check("screen", source)
    if screen["chosen"] != select(stats)["chosen"]:
        raise ValueError("Independent read of the screen disagrees")
    return {
        "source": source,
        "chosen": screen["chosen"],
        "screen": fingerprint(ROOT / "screen/summary.json"),
    }


def run(phase, jobs):
    """Use one independent process per simulator. Keep the parent as sole status writer."""
    with np.load(SAMPLE, allow_pickle=False) as f:
        stats = sets(f["h"], f["start"])
    level_file = ROOT / "levels.npz"
    if level_file.exists():
        with np.load(level_file, allow_pickle=False) as bank:
            for k, v in stats.items():
                np.testing.assert_array_equal(bank[k], v)
    else:
        save_npz(level_file, **stats)
    source = binding()
    frozen = ROOT / "freeze.json"
    summary = ROOT / phase / "summary.json"
    chosen = lock = None
    if phase == "freeze":
        if frozen.exists() or any((ROOT / p).exists() for p in ("replicate", "bearings")):
            raise ValueError("Lock already written or replication opened")
        stamp(frozen, snapshot(source, stats))
        log("Frozen additional Ant choices " + fingerprint(frozen))
        return
    if summary.exists():
        raise ValueError("Completed phase already exists")
    if phase in ("replicate", "bearings"):
        record = read(frozen)
        if record != snapshot(source, stats):
            raise ValueError("Stale lock")
        chosen = record["chosen"]
        lock = fingerprint(frozen)
        if phase == "bearings":
            check("replicate", source, lock)
    elif frozen.exists():
        raise ValueError("Already frozen")
    elif phase == "screen":
        check("pilot", source)
    signature = digest(phase, source, lock)
    work = entries(phase)

    def progress(done):
        publish_status(
            ROOT / "status.json",
            {"phase": phase, "split": "Ant posture", "done": done, "planned": len(work)},
        )

    progress(0)
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(work)),
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(stats, chosen, signature),
    ) as pool:
        tasks = [pool.submit(execute, item) for item in work]
        for i, job in enumerate(as_completed(tasks), 1):
            log(f"Ant posture {phase} {i}/{len(work)} {job.result()}")
            progress(i)
    result = {
        "phase": phase,
        "complete": True,
        "signature": signature,
        "hashes": manifest(phase),
        "starts": SPLITS[phase][1],
    }
    if phase == "pilot":
        errors = []
        for task in work:
            with np.load(path(task)) as f:
                errors.append(float(f["geometry_error"]))
        result.update(geometry_error=max(errors), identity_layers=4)
        log(f"Pilot forward-kinematics maximum error {max(errors)}")
    elif phase == "screen":
        result.update(select(stats))
        log(str(result["chosen"]))
    else:
        result.update(lock=lock, **extract(phase, chosen))
        log(str([(r["name"], r["tests"][0]["mean"], r["passed"]) for r in result["outcomes"]]))
    stamp(summary, result)
    log(f"Finished {phase} {fingerprint(summary)}")
