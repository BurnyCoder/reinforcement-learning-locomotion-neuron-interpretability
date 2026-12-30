"""Audit the archived MountainCar comparison without loading a policy or opening the simulator."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from locomotion.runtime import COUNT, read


def trajectory(initial, actions):
    """Independently replay Gym 0.21, including the stop before casting the new state."""
    # https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py
    x, v = map(float, initial)
    states = np.empty((len(actions) + 1, 2))
    states[0] = [x, v]
    hit = False
    score = 0.0
    for i, command in enumerate(actions):
        a = float(command)
        if hit or not -1.0 <= a <= 1.0:
            raise ValueError("Invalid motor command or actions after arrival")
        v = min(0.07, max(-0.07, v + (0.0015 * a - 0.0025 * math.cos(3 * x))))
        x = min(0.6, max(-1.2, x + v))
        if x == -1.2 and v < 0:
            v = 0.0
        hit = x >= 0.45 and v >= 0
        score += (100.0 if hit else 0.0) - 0.1 * math.pow(a, 2)
        x, v = float(np.float32(x)), float(np.float32(v))
        states[i + 1] = [x, v]
    return states, hit, score


def check_success(start, actions, row, budget):
    """A miss must use its entire original budget. Restarts do not refill the clock."""
    _, hit, reward = trajectory(start, actions)
    n = len(actions)
    if not (
        0 < n <= budget
        and (hit or n == budget)
        and hit == row["hit"]
        and n == row["steps"]
        and abs(reward - row["score"]) < 1e-9
    ):
        raise ValueError("Trajectory disagrees with reported duration, return or arrival")
    return n


def confirm_selection(record, selected):
    """Separate the set of eligible labels from diagnostics before recomputing the choice."""
    pool = [k for k in record if k.startswith(("partial-", "fit-"))]
    passed = [k for k in pool if not record[k]["failed"]]
    if passed:
        best = min(
            passed,
            key=lambda k: (
                record[k]["cost"]["total"],
                record[k]["cost"]["original"],
                record[k]["error"]["mean"],
            ),
        )
    else:
        best = min(
            pool,
            key=lambda k: (
                len(record[k]["failed"]),
                record[k]["error"]["mean"],
                record[k]["cost"]["total"],
            ),
        )
    if selected != best:
        raise ValueError("Selection differs from validation ordering")


def off_diagonals(hits, ref):
    """Independent check using exact one-sided SciPy binomial intervals."""

    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    def limit(count, side):
        return binomtest(int(count), len(hits), alternative=side).proportion_ci(confidence_level=0.975)

    lower = limit(np.sum(hits > ref), "greater").low
    upper = limit(np.sum(hits < ref), "less").high
    return lower - upper


def same(x, y):
    if not np.allclose(x, y, atol=1.0e-10, rtol=0.0):
        raise ValueError(f"Independent arithmetic disagrees: {x} and {y}")


def verify_trials(folder, split, record):
    """Reconstruct every stored action sequence and pair before accepting the tables."""
    data = read(folder / split / "trials.json")
    if len(data) != COUNT[split] or len({r["seed"] for r in data}) != len(data):
        raise ValueError("Missing or repeated reset")
    total = branches = 0
    for i, trial in enumerate(data):
        if trial["index"] != i or set(trial["arms"]) != set(record):
            raise ValueError("Wrong arm or start count")
        name = f"{i:04d}.npz"
        with np.load(folder / split / name, allow_pickle=False) as archive:
            traces = dict(archive)
        if split == "validation":
            with np.load(
                folder.parent / "transfer/car-ars/validation/actor" / name, allow_pickle=False
            ) as file:
                source = dict(file)
        else:
            source = traces
        cap = int(source["cap"])
        states = source["state"]
        commands = source["action"][:, 0]
        if trial["seed"] != int(source["seed"]) or not np.array_equal(
            trajectory(states[0], commands)[0], states
        ):
            raise ValueError("Original physical replay mismatch")
        times = trial["matched"]["steps"] if trial["matched"] else []
        if times:
            same(traces["path_single"][:, 8], trial["arms"]["original"]["projection"])
        for label, row in trial["arms"].items():
            shared = traces[label + "_shared"].astype(float)
            if shared.shape != commands.shape:
                raise ValueError("Shared trip must include every original decision")
            same(np.mean(abs(shared - commands)) / 2, row["error"])
            total += check_success(states[0], traces[label + "_actions"], row, cap)
            branches += 1
            for sign in ("minus", "plus"):
                if sign in row:
                    perturb = states[0] + [0, -0.002 if sign == "minus" else 0.002]
                    total += check_success(perturb, traces[label + "_" + sign], row[sign], cap)
                    branches += 1
            for j, t in enumerate(times):
                part = row["suffix"][j]
                for a, b in (("intact", "suffix"), ("held", "held")):
                    recorded = traces[f"{label}_{b}_{j}"]
                    total += check_success(states[t], recorded, part[a], cap - t)
                    branches += 1
                same(part["held"]["steps"] - part["intact"]["steps"], row["delay"][j])
    ref = np.array([r["arms"]["original"]["hit"] for r in data])
    for name, m in record.items():
        rows = [t["arms"][name] for t in data]
        hits = np.array([r["hit"] for r in rows])
        same(off_diagonals(hits, ref), m["success_lower"])
        same(hits.sum(), m["hits"])
        for key in ("error", "steps", "score", "projection", "delay"):
            value = [r[key] for r in rows if key not in ("projection", "delay") or r[key]]
            if value:
                same(np.mean(value), m[key]["mean"])
        if m["matches"] != sum(bool(t["matched"]) for t in data):
            raise ValueError("Mismatched paired denominator")
        expected = {
            "success": m["success_lower"] <= -0.05,
            "error": m["error"]["upper"] >= 0.05,
            "size": m["cost"]["total"] >= record["original"]["cost"]["total"],
        }
        for k in ("projection", "delay"):
            expected[k] = not m[k] or m[k]["lower"] <= 0
            expected["original_" + k] = bool(m[k]) and record["original"][k]["lower"] <= 0
        if set(m["failed"]) != {k for k, v in expected.items() if v}:
            raise ValueError("Incorrect pass or rejection")
    return {"branches": branches, "decisions": total, "starts": len(data), "arms": len(record)}


def content(f):
    """The public line ending convention applies to JSON, never to binary archives."""
    data = f.read_bytes()
    if f.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def verify(folder, split):
    """Verify the exact public lock and the source of each derived panel."""
    lock = read(folder / "freeze.json")
    record = read(folder / "validation/summary.json")
    choice = lock["choice"]
    confirm_selection(record, choice)
    if record[choice]["failed"] != lock["validation_failed"]:
        raise ValueError("Validation decision changed")
    if split == "circuit":
        assessment = read(folder / "circuit/summary.json")
        record = assessment["results"]
        if assessment["lock"] != content(folder / "freeze.json") or assessment["choice"] != choice:
            raise ValueError("Different assessment lock")
        if assessment["passed"] != (not record[choice]["failed"] and not lock["validation_failed"]):
            raise ValueError("Assessment overrode a failure")
    checked = verify_trials(folder, split, record)
    checked["files"] = {f.name: content(f) for f in sorted((folder / split).iterdir()) if f.is_file()}
    return checked


if __name__ == "__main__":
    import argparse

    from locomotion.runtime import save_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("validation", "circuit"))
    phase = parser.parse_args().split
    root = Path("results/ars-circuit")
    result = verify(root, phase)
    save_json(root / "audit" / (phase + ".json"), result)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}))
