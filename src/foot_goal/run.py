"""Run, resume and independently score the preregistered Ant target switch."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import log, read
from publication.status_read import publish_status
from sustained.design import WARM
from sustained.experiment import initialize, stack
from sustained.run_study import signature, stamp

from .analysis import describe, summarize
from .audit import check_matched, check_tip
from .design import COUNT, ROOT, inputs, record
from .trials import execute


def collect(lock, stats, token, jobs):
    """Only reuse files bound to the exact same actor, reset and analysis."""
    args = (stats, lock["candidate"], token)
    with ProcessPoolExecutor(
        jobs, mp_context=get_context("spawn"), initializer=initialize, initargs=args
    ) as pool:
        futures = [pool.submit(execute, i) for i in range(COUNT)]
        for done, f in enumerate(as_completed(futures), 1):
            index = f.result()
            log(f"Target switch body {index} complete ({done}/{COUNT})")
            publish_status(ROOT / "status.json", {"phase": "foot-goal", "done": done, "planned": COUNT})


def validate(lock, stats, token):
    """No actor is called in this phase. All measurements come from saved arrays."""
    import mujoco

    from locomotion.ant import Ant

    env = Ant()
    hashes = {}
    rows = []
    max_error = 0.0
    try:
        model = env.env.model
        data = mujoco.MjData(model)
        for i, reset in enumerate(lock["resets"]):
            path = record(i)
            with np.load(path, allow_pickle=False) as archive:
                f = dict(archive)
            if str(f["signature"]) != token or not np.array_equal(f["reset"], reset):
                raise ValueError(f"Mismatched record {i}")
            check_matched(f, i, lock["candidate"], stats)
            max_error = max(max_error, check_tip(f, model, data))
            hashes[path.name] = fingerprint(path)
            rows.append(
                {k: f[k] for k in ("motion", "stable", "healthy", "outside", "rms", "steps", "arrival")}
            )
    finally:
        env.close()
    block = stack(rows)
    outcomes = summarize(block["motion"][..., 1])
    return {
        **outcomes,
        "signature": token,
        "max_tip_error": max_error,
        "hashes": hashes,
        "branches": block["steps"].size,
        "hits": block["arrival"].sum(),
        "steps": block["steps"].sum(),
        "warm_steps": COUNT * 2 * WARM,
        "cells": describe(block),
    }


def run(stage, jobs):
    """Sign inputs before generation. Refuse differing inputs or outputs on replay."""
    stats, lock = inputs()
    freeze = ROOT / "freeze.json"
    if stage == "collect":
        stamp(freeze, lock)
    if read(freeze) != lock:
        raise ValueError("Inputs differ from freeze")
    token = signature("foot-goal", lock)
    if stage == "collect":
        collect(lock, stats, token, jobs)
        return
    summary = validate(lock, stats, token)
    stamp(ROOT / "summary.json", summary)
    log(
        {
            k: summary[k]
            for k in (
                "bodies",
                "steps",
                "max_tip_error",
                "contrasts",
                "direction",
                "reversal",
                "controls",
                "example",
            )
        }
    )
