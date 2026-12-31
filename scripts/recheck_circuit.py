"""Reconstruct the MountainCar decision from recorded commands without loading a policy.

The analysis follows reports/ars-circuit-protocol.md. It imports no study code.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path("results/ars-circuit")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check_trip(initial, commands, remaining, record):
    """Recompute the first arrival and return, including the final action penalty.

    https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L114
    The reset is double precision. Gym stores subsequent states in single precision.
    """
    x, v = map(float, initial)
    n = len(commands)
    assert 0 < n == record["steps"] <= remaining
    penalty = 0.0
    for step, value in enumerate(commands, 1):
        a = float(value)
        assert -1 <= a <= 1
        v += a * 0.0015 - 0.0025 * math.cos(3 * x)
        v = max(-0.07, min(0.07, v))
        x = max(-1.2, min(0.6, x + v))
        if x == -1.2 and v < 0:
            v = 0.0
        hit = x >= 0.45 and v >= 0
        if hit:
            assert step == n
        penalty += a * a * 0.1
        x, v = float(np.float32(x)), float(np.float32(v))
    assert (hit or n == remaining) and hit == record["hit"]
    assert abs(record["score"] - (100 * hit - penalty)) < 1e-10
    return n


def lower_difference(delta):
    """Two one-sided exact limits allocate half the error probability to each tail."""
    gains = binomtest(int(sum(delta > 0)), len(delta), alternative="greater")
    losses = binomtest(int(sum(delta < 0)), len(delta), alternative="less")
    return gains.proportion_ci(0.975).low - losses.proportion_ci(0.975).high


@lru_cache(maxsize=4)
def draws(n, split):
    rng = np.random.default_rng([20261229, 1604, split, n])
    return rng.choice(n, (10000, n), replace=True)


def summarize(values, split):
    """Keep both visits on a start together by accepting one contrast per reset."""
    x = np.asarray(values, dtype=float)
    assert x.ndim == 1 and np.isfinite(x).all()
    means = x[draws(len(x), split)].mean(axis=1)
    limits = np.percentile(means, [2.5, 5, 95, 97.5])
    return {
        "mean": x.mean(),
        "lower": limits[1],
        "upper": limits[2],
        "interval": limits[[0, 3]].tolist(),
    }


def check_reserved(trials):
    """Score common-state errors, closed-loop trips, suffixes and velocity perturbations."""
    count = commands = 0
    for i, trial in enumerate(trials):
        with np.load(ROOT / f"circuit/{i:04d}.npz") as z:
            assert int(z["seed"]) == trial["seed"] and int(z["index"]) == i
            states, cap, target = z["state"], int(z["cap"]), z["action"][:, 0]
            assert np.array_equal(target, z["original_actions"])
            times = trial["matched"]["steps"] if trial["matched"] else []
            for name, row in trial["arms"].items():
                shared = z[name + "_shared"].astype(float)
                assert shared.shape == target.shape
                assert abs(abs(shared - target).mean() / 2 - row["error"]) < 1e-12
                cases = [("actions", states[0], cap, row)]
                for key, dv in (("plus", 0.002), ("minus", -0.002)):
                    if key in row:
                        cases.append((key, states[0] + [0, dv], cap, row[key]))
                assert len(times) == len(row["suffix"]) == len(row["delay"])
                for j, t in enumerate(times):
                    pair = row["suffix"][j]
                    assert row["delay"][j] == pair["held"]["steps"] - pair["intact"]["steps"]
                    cases.append((f"suffix_{j}", states[t], cap - t, pair["intact"]))
                    cases.append((f"held_{j}", states[t], cap - t, pair["held"]))
                for key, state, budget, outcome in cases:
                    commands += check_trip(state, z[f"{name}_{key}"], budget, outcome)
                    count += 1
    return {"sequences": count, "commands": commands}


def compare(split, trials, table):
    """Reapply every directional gate before ranking the validation candidates."""
    original = np.array([t["arms"]["original"]["hit"] for t in trials], int)
    rows = {}
    for name, saved in table.items():
        records = [t["arms"][name] for t in trials]
        hits = np.array([r["hit"] for r in records], int)
        bound = lower_difference(hits - original)
        assert sum(hits) == saved["hits"] and abs(bound - saved["success_lower"]) < 1e-10
        row = {"hits": int(hits.sum()), "success_lower": bound}
        for key in ("error", "projection", "delay", "steps", "score"):
            paired = key in ("projection", "delay")
            panel = [r for r in records if not paired or len(r[key])]
            if paired:
                assert len(panel) == saved["matches"]
            values = [np.mean(r[key]) for r in panel]
            row[key] = summarize(values, split)
            for field, measured in row[key].items():
                np.testing.assert_allclose(measured, saved[key][field], atol=1e-10, rtol=0)
        rows[name] = row
    passing = []
    for name, row in rows.items():
        cost = table[name]["cost"]
        row["passes"] = bool(
            cost["total"] < table["original"]["cost"]["total"]
            and row["success_lower"] > -0.05
            and row["error"]["upper"] < 0.05
            and all(a[k]["lower"] > 0 for a in (row, rows["original"]) for k in ("projection", "delay"))
        )
        assert row["passes"] == (not table[name]["failed"])
        if row["passes"] and name.startswith(("fit-", "partial-")):
            passing.append((cost["total"], cost["original"], row["error"]["mean"], name))
    return rows, min(passing, key=lambda x: x[:3])[-1]


def main():
    """Resolve the selection on validation before reading the reserved panel."""
    validation = read("validation/trials.json")
    val, choice = compare(2, validation, read("validation/summary.json"))
    freeze = read("freeze.json")
    assert choice == freeze["choice"]
    trials = read("circuit/trials.json")
    seeds = [r["seed"] for r in validation + trials]
    assert len(set(seeds)) == len(seeds) and (len(validation), len(trials)) == (128, 256)
    counts = check_reserved(trials)
    summary = read("circuit/summary.json")
    test, _ = compare(4, trials, summary["results"])
    assert test[choice]["passes"] == summary["passed"]
    output = Path("results/cpu-release/circuit.json")
    output.parent.mkdir(exist_ok=True)
    report = dict(choice=choice, validation=val, circuit=test, **counts)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(choice, counts, test[choice])


if __name__ == "__main__":
    main()
