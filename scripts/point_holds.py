"""Run one prospective PointMass phase from the published design and sample."""

import argparse
import atexit
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import canonical_json, fingerprint
from locomotion.runtime import log, read, save_json
from supplement.point_design import BASE, FREE, HOLD, ROOT, SIZES, WIDTHS, plan, streams, unit_stats
from supplement.point_stats import summarize
from transfer.lock import files_hash
from transfer.trials import sample


def initialize(phase, stats, candidates, binding):
    """Use a separate physics instance per worker and the exact single-action checkpoint."""
    import torch

    from transfer.actor import load
    from transfer.tasks import make

    global args
    torch.set_num_threads(1)
    env = make("pointmass")
    atexit.register(env.close)
    args = (env, load("pointmass")[0], phase, stats, candidates, binding)


def work(job):
    from supplement.point_paths import trial

    return trial(*args[:3], *job, *args[3:])


def source():
    """Bind the primary observations, policy revision, inference code and assessment plan."""
    files = [
        BASE / "discovery/sample.npz",
        BASE / "discovery/summary.json",
        Path("configs/transfer.json"),
        Path("results/sources/transfer.json"),
        Path("uv.lock"),
        Path("reports/point-hold-protocol.md"),
        Path("scripts/point_holds.py"),
        *sorted(Path("src/supplement").glob("point_*.py")),
        *sorted(Path("src/transfer").glob("*.py")),
        *sorted(Path("src/locomotion").glob("*.py")),
    ]
    return {"files": files_hash(files), "seeds": streams()}


def load_phase(phase, config):
    """Require the original evidence. Validate archived digests before subsequent phases."""
    report = read(ROOT / phase / "summary.json")
    if (
        not report["complete"]
        or report["source"] != config
        or report["phase"] != phase
        or len(report["hashes"]) != SIZES[phase]
    ):
        raise ValueError(f"{phase} source changed or incomplete")
    for name, digest in report["hashes"].items():
        if fingerprint(ROOT / phase / name) != digest:
            raise ValueError("Changed recording " + name)
    return report


def select(config, stats):
    """Recompute the selection from every position at release without opening a new start."""
    load_phase("pilot", config)
    report = load_phase("screen", config)
    shifts = []
    for name in sorted(report["hashes"]):
        with np.load(ROOT / "screen" / name, allow_pickle=False) as record:
            points = record["state"][:, HOLD, :2]
            np.testing.assert_array_equal(record["ids"], np.arange(-1, sum(WIDTHS)))
            shifts.append(points[1:] - points[0])
    selected = plan(shifts, stats)
    return {
        "source": config,
        "candidates": selected,
        "screen": fingerprint(ROOT / "screen/summary.json"),
        "eligible": len(selected) == 2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*SIZES, "freeze"])
    parser.add_argument("--jobs", type=int, default=5)
    options = parser.parse_args()
    phase = options.phase
    config = source()
    discovery = sample(BASE, "discovery")
    np.testing.assert_equal(np.unique(discovery["start"], return_counts=True)[1], 32)
    stats = unit_stats(np.column_stack([discovery["h0"], discovery["h1"]]))
    path = ROOT / "freeze.json"
    if phase == "freeze":
        if path.exists() or (ROOT / "replicate").exists():
            raise ValueError("Selection already fixed or replication already opened")
        result = select(config, stats)
        save_json(path, result)
        canonical_json(path)
        log(f"Candidates {result['candidates']}, digest {fingerprint(path)}")
        return
    selected = []
    if phase == "replicate":
        result = select(config, stats)
        if result != read(path) or not result["eligible"]:
            raise ValueError("Missing or invalid directional pair")
        selected = result["candidates"]
    elif phase == "screen":
        load_phase("pilot", config)
    output = ROOT / phase / "summary.json"
    if output.exists():
        raise ValueError("Completed phase. Use a fresh checkout for a new run.")
    binding = hashlib.sha256(json.dumps([config, phase, selected], sort_keys=True).encode()).hexdigest()
    jobs = list(enumerate(config["seeds"][phase]))
    hashes = {}
    with ProcessPoolExecutor(
        max_workers=min(len(jobs), options.jobs),
        mp_context=get_context("spawn"),
        initializer=initialize,
        initargs=(phase, stats, selected, binding),
    ) as pool:
        for i, (name, digest) in enumerate(pool.map(work, jobs), 1):
            hashes[name] = digest
            log(f"PointMass {phase} {i}/{len(jobs)}")
            save_json(ROOT / "status.json", {"phase": phase, "completed": i, "total": len(jobs)})
    if len(hashes) != len(jobs):
        raise ValueError("Missing start")
    report = {
        "phase": phase,
        "complete": True,
        "hashes": hashes,
        "source": config,
        "binding": binding,
        "starts": len(jobs),
        "arms": {"pilot": 4, "screen": 1 + sum(WIDTHS), "replicate": 35}[phase],
        "decisions": HOLD + (0 if phase == "screen" else FREE),
    }
    if phase == "replicate":
        arrays = {k: [] for k in ("state", "outside", "norm_error")}
        for name in sorted(hashes):
            with np.load(ROOT / phase / name, allow_pickle=False) as record:
                for k, v in arrays.items():
                    v.append(record[k])
        result = summarize(*(np.stack(v) for v in arrays.values()), selected)
        report.update(freeze=fingerprint(path), result=result)
        log(str(result["tests"]))
    save_json(output, report)
    canonical_json(output)
    log(f"Finished {phase} {fingerprint(output)}")


if __name__ == "__main__":
    main()
