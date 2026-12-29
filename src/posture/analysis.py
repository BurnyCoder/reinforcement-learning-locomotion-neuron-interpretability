"""Reduce complete Ant runs. All conditions use one fixed order and paired starts."""

import numpy as np

from sustained.design import UNITS
from sustained.experiment import BLOCK

from .selection import ROOT, SPLITS, choose
from .statistics import contrasts
from .trials import path


def select(stats):
    """Combine blocks only when all share the same warm trajectory, goal and intact outcome."""
    count = SPLITS["screen"][1]
    delta = np.empty((count, UNITS, 4, 14))
    stable = np.zeros(delta.shape[:-1], dtype=bool)
    for i in range(count):
        ref = None
        for b in range(0, UNITS, BLOCK):
            with np.load(path(("screen", i, b)), allow_pickle=False) as f:
                common = [f[name] for name in ("warm", "warm_actions", "base", "reset", "axis", "goal")]
                if ref is None:
                    ref = common
                for a, c in zip(common, ref, strict=True):
                    np.testing.assert_array_equal(a, c)
                delta[i, b : b + BLOCK] = (f["motion"] - f["base"]).reshape(BLOCK, 4, 14)
                stable[i, b : b + BLOCK] = f["stable"].reshape(BLOCK, 4)
    return {
        "stable": stable.mean(),
        "conditions": int(stable.size),
        "chosen": choose(delta, stable, stats),
    }


def extract(phase, candidates):
    """Select the frozen outcome and sign for all arms, including the comparison neurons."""
    split, n = SPLITS[phase]
    fields = ("motion", "stable", "healthy", "arrival", "steps", "outside", "rms")
    series = {k: [] for k in fields}
    names = None
    for i in range(n):
        with np.load(ROOT / phase / f"{i:03d}.npz", allow_pickle=False) as f:
            if names is None:
                names = f["names"].tolist()
            np.testing.assert_array_equal(f["names"], names)
            for k, values in series.items():
                values.append(f[k])
    data = {k: np.stack(v) for k, v in series.items()}
    active = [names.index(f"{j}_full") for j in range(len(candidates))]
    signed = data["motion"][..., [c["feature"] for c in candidates]] * [c["sign"] for c in candidates]
    delta = signed[:, active] - signed[:, :1]
    results = []
    for j, c in enumerate(candidates):
        arm = {
            f"{kind}": [names.index(f"{j}_{kind}")]
            for kind in (["full", "pulse", "half", "sham"] if split == 6 else ["full"])
        }
        if split == 6:
            for kind in ("peer", "random"):
                arm[kind] = [names.index(f"{j}_{kind}{d}") for d in range(8)]
        arm["original"] = [0]
        effects = []
        for compare in ["original", "peer", "random"] if split == 6 else ["original"]:
            effects.append(signed[:, active[j], j] - signed[:, arm[compare], j].mean(axis=1))
        results.append((arm, np.column_stack(effects)))
    values = np.stack([x[1] for x in results], axis=1)
    rows = contrasts(values, data["stable"][:, active], [c["diagnostic"] for c in candidates], split)
    for j, (row, (arm, _)) in enumerate(zip(rows, results, strict=True)):
        row["candidate"] = candidates[j]
        row["arms"] = {
            group: {"value": signed[:, ix, j].mean(), **{k: data[k][:, ix].mean() for k in fields[1:]}}
            for group, ix in arm.items()
        }
        row["median"] = np.median(values[:, j, 0])
        row["example_shift"] = values[row["example"], j, 0]
    return {
        "outcomes": rows,
        "mean_effects": delta.mean(0),
        "n": n,
        "arms": len(names),
        "commands": int(data["steps"].sum()),
        "values": values,
    }
