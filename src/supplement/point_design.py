"""Frozen choices for reports/point-hold-protocol.md. No simulator or language calls."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from locomotion.runtime import COUNT

ROOT = Path("results/point-hold")
BASE = Path("results/transfer/pointmass")
SIZES = {"pilot": 2, "screen": 16, "replicate": 128}
WIDTHS = (300, 200)
WARM, HOLD, FREE = 250, 80, 120
RADIUS = 0.015
DRAWS = 8


def streams():
    """Only these streams may initialize the added study. No circuit state is sampled."""
    from transfer.actor import stream

    prior = {stream("pointmass", s, i) for s, n in COUNT.items() for i in range(n)}
    seeds = {
        tag: [
            int(np.random.SeedSequence([20261229, 961, k, i, 0]).generate_state(1)[0]) for i in range(n)
        ]
        for k, (tag, n) in enumerate(SIZES.items())
    }
    flat = [seed for batch in seeds.values() for seed in batch]
    if prior.intersection(flat) or len(set(flat)) != len(flat):
        raise ValueError("PointMass reset overlap")
    return seeds


def layer_unit(index):
    """The global index follows the ordering of the feedforward policy."""
    if not 0 <= index < sum(WIDTHS):
        raise ValueError("Unrecognized unit")
    return (0, index) if index < WIDTHS[0] else (1, index - WIDTHS[0])


def axis(start, candidate, draw, width):
    """Isotropic signed-length control, fixed throughout its feedback trajectory."""
    v = np.random.default_rng([20261229, 961, 2, start, 1 + DRAWS * candidate + draw]).normal(
        size=width
    )
    return v / np.linalg.norm(v)


def unit_stats(activity):
    """All PointMass trials are full length and receive the same number of observations."""
    x = np.asarray(activity, dtype=float)
    if x.ndim != 2 or x.shape[1] != sum(WIDTHS) or not np.isfinite(x).all():
        raise ValueError("Wrong activation sample")
    high = x.max(axis=0)
    return {
        "high": high,
        "low": x.min(axis=0),
        "positive": (x > 0).mean(axis=0),
        "rms": np.sqrt(((x - high) ** 2).mean(axis=0)),
    }


def angle(means):
    """Unsigned angle using the absolute two-dimensional determinant and dot product."""
    a, b = np.moveaxis(np.asarray(means, float), -2, 0)
    cross = np.abs(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    dot = (a * b).sum(axis=-1)
    return np.where((cross == 0) & (dot == 0), 0.0, np.degrees(np.arctan2(cross, dot)))


def intervention(h, unit, level, axis=None, dose=None):
    """Recompute a scalar edit from the live response or replay it along a fixed direction."""
    result = h.copy()
    if axis is None:
        result[unit] = level
        return result, float(result[unit]) - float(h[unit])
    if dose is None or abs(float(axis @ axis) - 1) > 1e-10:
        raise ValueError("Missing or non-unit signed control")
    result += axis * dose
    return result, float(dose)


def peers(stats, index, banned):
    """Choose same-layer neighbors in ranks of positive frequency and distance to maximum."""
    layer, _ = layer_unit(index)
    group = np.arange(sum(WIDTHS[:layer]), sum(WIDTHS[: layer + 1]))
    ranks = np.column_stack([rankdata(stats[k][group]) for k in ("positive", "rms")])
    distance = ((ranks - ranks[group == index]) ** 2).sum(axis=1)
    order = group[np.argsort(distance, kind="stable")]
    chosen = [int(i) for i in order if i not in banned and stats["high"][i] > stats["low"][i]]
    if len(chosen) < DRAWS:
        raise ValueError("Insufficient eligible peers")
    return chosen[:DRAWS]


def plan(displacements, stats):
    """Rank all units on fresh screen starts. Reject parallel choices even if prominent."""
    x = np.asarray(displacements, float)
    if x.ndim != 3 or x.shape[1:] != (sum(WIDTHS), 2) or not np.isfinite(x).all():
        raise ValueError("Invalid screen trajectories")
    m = x.mean(axis=0)
    length = np.linalg.norm(m, axis=1)
    score = length - np.sqrt(np.mean(((x - m) ** 2).sum(axis=-1), axis=0))
    ranked = [
        int(i)
        for i in np.argsort(-score, kind="stable")
        if length[i] > 0 and stats["high"][i] > stats["low"][i]
    ]
    if not ranked:
        return []
    chosen = ranked[:1] + [i for i in ranked[1:] if m[i] @ m[ranked[0]] <= 0][:1]
    result = []
    for i in chosen:
        layer, j = layer_unit(i)
        result.append(
            {
                "index": i,
                "layer": layer,
                "unit": j,
                "level": float(stats["high"][i]),
                "direction": (m[i] / length[i]).tolist(),
                "mean": m[i].tolist(),
                "score": float(score[i]),
                "peers": peers(stats, i, chosen),
            }
        )
    return result
