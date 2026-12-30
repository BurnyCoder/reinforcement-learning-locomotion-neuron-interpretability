"""Paired factorial contrasts following reports/foot-goal-protocol.md.

The bootstrap resamples whole bodies with replacement. This preserves all paired
counterfactuals, as in https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html .
"""

import numpy as np

from sustained.design import MASTER

from .design import COUNT, SPLIT, arms

KEYS = ("interaction", "east", "south_drop", "over_peers", "over_random")


def changes(y):
    """Subtract untreated outcomes separately in each of four goal/history cells."""
    y = np.asarray(y, dtype=float)
    if y.shape != (COUNT, 2, 2, len(arms())) or not np.isfinite(y).all():
        raise ValueError("Incomplete paired blocks")
    return y - y[..., :1]


def effects(y):
    """Build the prespecified five signed contrasts per body in physical units."""
    cell = changes(y).mean(axis=1)
    east, south = cell[:, :, 2].T
    diff = cell[:, 0] - cell[:, 1]
    d = east - south
    return np.column_stack(
        (d, east, -south, d - diff[:, 4:12].mean(axis=1), d - diff[:, 12:].mean(axis=1))
    )


def estimate(rows):
    """One draw matrix for all contrasts. The fifth-percentile budget is shared."""
    rng = np.random.default_rng([MASTER, 901, SPLIT, 999])
    draw = rng.integers(COUNT, size=(10000, COUNT))
    low, left, right = np.quantile(rows[draw].mean(axis=1), [0.05 / len(KEYS), 0.025, 0.975], axis=0)
    return {
        k: {"mean": rows[:, i].mean(), "ci": [left[i], right[i]], "lower": low[i]}
        for i, k in enumerate(KEYS)
    }


def summarize(y):
    """Keep superiority to controls and opposite signs distinct from an interaction."""
    rows = effects(y)
    intervals = estimate(rows)
    ok = [bool(intervals[k]["lower"] > 0) for k in KEYS]
    d = rows[:, 0]
    return {
        "contrasts": intervals,
        "direction": ok[0],
        "reversal": all(ok[:3]),
        "controls": ok[0] and all(ok[3:]),
        "example": int(np.argmin(abs(d - np.median(d)))),
        "bodies": COUNT,
        "positive_interaction": int((d > 0).sum()),
        "paired_reversal": int(((rows[:, 1] > 0) & (rows[:, 2] > 0)).sum()),
        "by_body": rows,
    }


def describe(block):
    """Report unfiltered diagnostics by history, direction and arm family."""
    cells = {}
    groups = {
        "original": slice(0, 1),
        "sham": slice(1, 2),
        "full": slice(2, 3),
        "maximum": slice(3, 4),
        "peers": slice(4, 12),
        "random": slice(12, 20),
    }
    for name, ids in groups.items():

        def average(key, selected=ids):
            return block[key][:, :, :, selected].mean(axis=(0, 3))

        motion = average("motion")
        cells[name] = {
            k: average(k) for k in ("stable", "healthy", "outside", "rms", "arrival", "steps")
        }
        cells[name].update(tips=motion[:, :, 1:5], torso=-motion[:, :, 5])
    return cells
