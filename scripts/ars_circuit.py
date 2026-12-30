"""Fit and freeze the one-layer ARS reconstruction, then assess a published lock once."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ars_circuit.fit import search
from ars_circuit.model import UNIT, candidates, controls, inventory, ranking
from ars_circuit.registry import BASE, KEY, LOCK, ROOT, digest, inputs, locked, seed_check
from ars_circuit.stats import choose, estimate, summarize
from ars_circuit.worker import schedule
from locomotion.freeze import canonical_json
from locomotion.runtime import COUNT, log, read, save_json
from transfer.actor import load
from transfer.trials import sample


def ledger(actor, rules, configs, rows, split):
    """Report each decision separately even if two controls share exactly the same policy."""
    ref = [r["arms"]["original"] for r in rows]
    original = inventory(actor, rules, {})["total"]
    out = {}
    for name, cfg in configs.items():
        trial = [r["arms"][name] for r in rows]
        out[name] = summarize(trial, ref, split, inventory(actor, rules, cfg), original)
        if "plus" in trial[0]:
            out[name]["sensitivity"] = {}
            for dv in ("minus", "plus"):
                report = {}
                for k in ("hit", "steps", "score"):
                    a, b = [np.array([r[dv][k] for r in data], float) for data in (trial, ref)]
                    report[k] = estimate(a, split)
                    report[k + "_diff"] = estimate(a - b, split)
                out[name]["sensitivity"][dv] = report
    return out


def fit_and_freeze(actor, jobs):
    """The discovery archive supplies all fitted coefficients. Only validation ranks alternatives."""
    if LOCK.exists() or (ROOT / "circuit").exists():
        raise ValueError("This construction is already frozen")
    sources = inputs()
    seeds = seed_check()
    (nominee,) = read(BASE / "edits/discovery/summary.json")["candidates"]
    if nominee["layer"] != 0 or nominee["unit"] != UNIT or actor.widths != (16,):
        raise ValueError("Unexpected original checkpoint or discovery nominee")
    d, v = [sample(BASE, phase) for phase in ("discovery", "validation")]
    schedule("discovery", actor, jobs)
    data = search(d, v)
    rules = [r["rules"][r["selected"]] for r in data[:-2]]
    configs = {"original": {}, **candidates(actor, d, rules)}
    save_json(ROOT / "rules.json", data)
    save_json(ROOT / "curve.json", {"impact": ranking(actor, d), "configs": configs})
    # The initial replay failure concerned reset precision, after these outputs were computed.
    # Bind this rerun to exactly the same selection inputs as the interrupted attempt.
    retired = read(ROOT / "retired/reset-rounding/manifest.json")
    for path, expected in retired["fitted_before_failure"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Restart changed an existing fit at {path}")
    rows = schedule("validation", actor, jobs, rules, configs)
    record = ledger(actor, rules, configs, rows, "validation")
    width = len(rules)
    choice = choose(record)
    partial = choose(record, "partial", width)
    fit = choose(record, "fit", width)
    save_json(ROOT / "validation/summary.json", record)
    labels = ["original", choice, partial, fit, f"partial-{width:02d}", f"fit-{width:02d}"]
    test = {k: configs[k] for k in labels}
    test.update(controls(actor, d, rules, configs[choice]))
    if sources != inputs():
        raise ValueError("Source changed during construction")
    files = [ROOT / "rules.json", ROOT / "curve.json", ROOT / "validation/summary.json"]
    for s in ("discovery", "validation"):
        files.extend([ROOT / s / "paths.json", ROOT / s / "trials.json"])
        files.extend(ROOT / s / f"{i:04d}.npz" for i in range(COUNT[s]))
    for f in files:
        if f.suffix == ".json":
            canonical_json(f)
    evidence = {p.as_posix(): digest(p) for p in files}
    save_json(
        LOCK,
        {
            "inputs": sources,
            "seeds": seeds,
            "evidence": evidence,
            "choice": choice,
            "best_partial": partial,
            "best_reconstruction": fit,
            "validation_failed": record[choice]["failed"],
            "configs": test,
            "rules": rules,
        },
    )
    canonical_json(LOCK)
    log(f"Validation choice {choice}, failed {record[choice]['failed']}, lock {digest(LOCK)}")


def assess(actor, jobs, sha):
    """The absence of success on validation cannot be rescued by later controllers."""
    lock = locked(sha)
    target = ROOT / "circuit/summary.json"
    if target.exists():
        raise ValueError("Assessment has already finished")
    choice = lock["choice"]
    rules, configs = lock["rules"], lock["configs"]
    rows = schedule("circuit", actor, jobs, rules, configs, choice)
    if [r["seed"] for r in rows] != lock["seeds"]:
        raise ValueError("Unexpected circuit seeds")
    record = ledger(actor, rules, configs, rows, "circuit")
    passed = not lock["validation_failed"] and not record[choice]["failed"]
    if lock != locked(sha):
        raise ValueError("Published lock changed during assessment")
    save_json(target, {"lock": sha, "choice": choice, "passed": passed, "results": record})
    log(f"Reserved {choice}, failed {record[choice]['failed']}, overall pass {passed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "assess", "verify"])
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--lock-sha")
    cfg = parser.parse_args()
    if cfg.jobs < 1:
        parser.error("Use a positive worker count")
    if cfg.phase == "verify":
        log(f"Verified files for {locked(cfg.lock_sha)['choice']} without opening a circuit reset")
        return
    torch.set_num_threads(1)
    actor, _ = load(KEY)
    if cfg.phase == "fit":
        fit_and_freeze(actor, cfg.jobs)
    else:
        assess(actor, cfg.jobs, cfg.lock_sha)


if __name__ == "__main__":
    main()
