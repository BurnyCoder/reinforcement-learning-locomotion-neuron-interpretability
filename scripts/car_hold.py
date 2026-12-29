"""Reproduce the original MountainCar suffixes before adding sustained controls."""

import argparse
import atexit
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import canonical_json
from locomotion.runtime import log, read, save_json
from supplement.car_hold import BASE, N_CONTROL, ROOT, contrasts, groups, median_location, run_one
from transfer.actor import load
from transfer.tasks import make


def initialize(config, phase):
    """Match the original one-row operation order with one environment per worker."""
    import torch

    global args
    torch.set_num_threads(1)
    env = make("car-ars")
    atexit.register(env.close)
    args = (env, load("car-ars")[0], config, phase)


def work(i):
    return run_one(*args[:3], i, args[-1])


def summarize(report):
    """Retain missed arrivals, both recipients and all controls in the printed summary."""
    rows = []
    ids = []
    for name in sorted(report["hashes"]):
        with np.load(ROOT / "controls" / name) as f:
            rows.append(f["arms"])
            ids.append(int(f["index"]))
    a = np.stack(rows)
    steps, hits, outside, error = np.moveaxis(a, -1, 0)
    delay = steps[:, :, 1] - steps[:, :, 0]
    idx, recipient = median_location(delay)
    report.update(
        illustration=[ids[idx], recipient],
        delay=contrasts(steps),
        exact_median=np.median(delay),
        example_delay=delay[idx, recipient],
        max_norm_error=error.max(),
        comparisons=steps.size,
    )
    for name, m in [("steps", steps), ("arrived", hits), ("outside", outside)]:
        report[name] = {k: y.mean() for k, y in groups(m).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["replay", "controls"])
    parser.add_argument("--jobs", type=int, default=4)
    cfg = parser.parse_args()
    prior = read(BASE / "edits/test/summary.json")
    (c,) = read(BASE / "edits/discovery/summary.json")["candidates"]
    if len(c["peers"]) != N_CONTROL or any(
        c[k] != prior["candidates"][0][k] for k in ("unit", "peers")
    ):
        raise ValueError("Unexpected ARS selection")
    layer = read(BASE / "rules/layer-0.json")
    config = {**c, "limits": np.array([layer["low"], layer["high"]])}
    if cfg.phase == "controls":
        before = read(ROOT / "replay/summary.json")
        if not (
            before["complete"] and before["matched"] == prior["matched"] and before["candidate"] == c
        ):
            raise ValueError("Missing or incompatible replay")
        config["hashes"] = before["hashes"]
    output = ROOT / cfg.phase / "summary.json"
    if output.exists():
        raise ValueError("This phase is already published")
    hashes = {}
    with ProcessPoolExecutor(
        max_workers=cfg.jobs,
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(config, cfg.phase),
    ) as pool:
        for i, row in enumerate(pool.map(work, range(prior["planned"]))):
            if row:
                hashes[row[0]] = row[1]
            log(f"ARS {cfg.phase} {i + 1}/{prior['planned']}")
            save_json(
                ROOT / "status.json",
                {"phase": cfg.phase, "completed": i + 1, "total": prior["planned"]},
            )
    if len(hashes) != prior["matched"]:
        raise ValueError("Original match set changed")
    result = {
        "complete": True,
        "phase": cfg.phase,
        "candidate": c,
        "matched": len(hashes),
        "hashes": hashes,
        "planned": prior["planned"],
        "missing": prior["missing"],
    }
    if cfg.phase == "controls":
        summarize(result)
    save_json(output, result)
    canonical_json(output)
    log(str({k: v for k, v in result.items() if k != "hashes"}))


if __name__ == "__main__":
    main()
