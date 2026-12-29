"""Paired effects on the three fixed outcomes. Candidate selection uses screen data only."""

from functools import lru_cache

import numpy as np

from .design import COUNTS, MARGINS, MASTER, median_id, pick
from .experiment import files, path


@lru_cache(maxsize=4)
def draws(n, split):
    """Reuse complete reset draws across all effects and control contrasts."""
    return np.random.default_rng([MASTER, 902, split]).integers(n, size=(10000, n))


def estimate(values, split):
    """Positive signed shifts support the direction chosen during screening."""
    v = np.asarray(values, dtype=float)
    means = v[draws(len(v), split)].mean(axis=1)
    lower, l, h = np.quantile(means, [0.05 / 9, 0.025, 0.975])
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "positive": float((v > 0).mean()),
        "ci": [float(l), float(h)],
        "lower": float(lower),
    }


def select(stats):
    """Discover distinct units without inspecting any future test bodies."""
    rows = []
    health = []
    for i in range(COUNTS["screen"]):
        blocks = []
        ok = []
        first = None
        for item in (v for v in files("screen", i + 1) if v[1] == i):
            with np.load(path(item)) as f:
                if first is None:
                    first = f["base"]
                np.testing.assert_array_equal(f["base"], first)
                blocks.append(f["delta"])
                ok.append(f["stable"])
        rows.append(np.vstack(blocks).reshape(-1, 3, 3))
        health.append(np.concatenate(ok).reshape(-1, 3))
    effects = np.stack(rows)
    stable = np.stack(health)
    return {
        "candidates": pick(effects, stable, stats),
        "n": len(rows),
        "contrasts": int(stable.size),
        "stable_fraction": float(stable.mean()),
    }


def combine(phase):
    """Keep rows indexed by reset for uncertainty, independent checks and plotting."""
    columns = (
        "pose",
        "stable",
        "steps",
        "arrival",
        "distance",
        "outside",
        "rms",
        "health_faults",
        "at_distance",
        "axis",
        "xy",
        "end",
    )
    data = {name: [] for name in columns}
    names = None
    for item in files(phase, COUNTS[phase]):
        with np.load(path(item)) as f:
            if names is None:
                names = f["names"]
            np.testing.assert_equal(names, f["names"])
            for name in columns:
                data[name].append(f[name])
    return {"names": names, **{k: np.stack(v) for k, v in data.items()}}


def evaluate(phase, data, chosen):
    """Contrast the same three interventions on held-out poses. Never optimize the displayed start."""
    split = list(COUNTS).index(phase)
    names = data["names"].tolist()
    main = phase == "replicate"
    pose = data["pose"]
    results = []
    for j, c in enumerate(chosen):

        def ids(arm, j=j):
            return (
                [0]
                if arm == "original"
                else [i for i, k in enumerate(names) if k.startswith(f"{j}_{arm}")]
            )

        arms = ["original", "full"] + (["sham", "half", "pulse", "peer", "random"] if main else [])
        details = {}
        vectors = {}
        for arm in arms:
            ix = ids(arm)
            expected = 8 if arm in ("peer", "random") else 1
            if len(ix) != expected:
                raise ValueError("Missing or repeated arm")
            y = pose[:, ix, :].mean(1) - pose[:, 0, :]
            vectors[arm] = c["sign"] * y[:, j]
            details[arm] = dict(
                effect=estimate(vectors[arm], split),
                matrix=y.mean(0).tolist(),
                **{
                    k: float(data[k][:, ix].mean())
                    for k in (
                        "arrival",
                        "stable",
                        "outside",
                        "health_faults",
                        "steps",
                        "rms",
                        "distance",
                        "at_distance",
                    )
                },
            )
        out = {"candidate": c, "arms": details, "illustration": median_id(vectors["full"])}
        if main:
            contrasts = {
                arm: estimate(vectors["full"] - vectors[arm], split)
                for arm in ("original", "peer", "random")
            }
            passed = (
                not c["diagnostic"]
                and details["full"]["stable"] >= 0.90
                and contrasts["original"]["lower"] > MARGINS[j]
                and min(contrasts[k]["lower"] for k in ("peer", "random")) > 0
            )
            out.update(contrasts=contrasts, margin=MARGINS[j], passed=bool(passed))
        results.append(out)
    return {"n": len(pose), "outcomes": results}
