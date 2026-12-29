"""Implement the prespecified levels, exclusions and independent reset streams."""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from locomotion import runtime
from sustained.design import COUNTS, MASTER, UNITS, WIDTH, levels, seeds

ROOT = Path("results/ant-posture")
SPLITS = {"pilot": (4, 2), "screen": (5, 16), "replicate": (6, 128), "bearings": (7, 64)}
ORIGINAL = (217, 802, 259)
LEVELS = ("zero", "99.5th percentile", "maximum", "twice maximum")
NAMES = ("left", "foot", "crouch", "lean", "spring", "hip", "inversion")
THRESHOLDS = (0.5, 0.09, 0.06, 9.0, 0.045, 15.0, 0.20)
# Column indices into the per-decision series. The order also determines tie breaks.
FEATURES = (
    ((0, 1),),
    tuple((k, 1) for k in range(1, 5)),
    ((5, 1),),
    tuple((k, s) for k in (6, 7) for s in (1, -1)),
    ((8, 1),),
    tuple((k, s) for k in range(9, 13) for s in (1, -1)),
    ((13, 1),),
)


def streams():
    """Reject duplicate body seeds across both supplements and all prior experiment streams."""
    from locomotion.steering import PHASES

    old = {runtime.seed(k, i) for k, n in runtime.COUNT.items() for i in range(n)}
    old.update(seeds(s, i)[0] for s, n in enumerate(COUNTS.values()) for i in range(n))
    for code, n in PHASES.values():
        for i in range(n):
            old.add(int(np.random.SeedSequence([MASTER, code, i]).spawn(1)[0].generate_state(1)[0]))
    new = {k: [seeds(s, i) for i in range(n)] for k, (s, n) in SPLITS.items()}
    active = [r[0] for batch in new.values() for r in batch]
    if len(set(active)) != len(active) or set(active) & old:
        raise ValueError("Body reset collision")
    return new


def sets(activity, starts):
    """Extend the original equal-trip levels with one explicitly artificial intervention."""
    from locomotion.rules import weights

    stats = levels(activity, starts)
    doubled = 2 * stats["high"]
    x = activity.reshape(len(starts), UNITS).astype(float)
    typical = np.sqrt(np.average((x - doubled) ** 2, axis=0, weights=weights(starts)))
    stats["level"] = np.column_stack((stats["level"], doubled))
    stats["rms"] = np.column_stack((stats["rms"], typical))
    return stats


def neighbors(stats, index, k, excluded):
    """Rank-match eight other same-layer units. Retain peers whose change is zero."""
    group = index // WIDTH * WIDTH + np.arange(WIDTH)
    r = rankdata(np.column_stack((stats["positive"][group], stats["rms"][group, k])), axis=0)
    d = np.square(r - r[index % WIDTH]).sum(axis=1)
    return [int(i) for i in group[np.argsort(d, kind="stable")] if i not in excluded][:8]


def choose(delta, stable, stats):
    """Freeze a unique neuron, level and measurement component per new comparison."""
    if (
        delta.shape != (16, UNITS, 4, 14)
        or stable.shape != delta.shape[:3]
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Incomplete screen")
    bank = stats["level"]
    natural = (bank >= stats["low"][:, None]) & (bank <= stats["high"][:, None])
    available = (stats["high"] > stats["low"]) & ~np.isin(np.arange(UNITS), ORIGINAL)
    picked = []
    for j, features in enumerate(FEATURES):
        x = np.stack([delta[..., k] * s for k, s in features], axis=-1)
        avg = x.mean(axis=0)
        sd = x.std(axis=0, ddof=1)
        score = avg - sd
        viable = available[:, None, None] & (avg > 0)
        if j != 6:
            viable &= stable.all(axis=0)[..., None]
        preferred = viable & natural[..., None] & (score > THRESHOLDS[j])
        diagnostic = not viable.any()
        valid = preferred if preferred.any() else viable
        if diagnostic:
            valid = available[:, None, None]
        if j == 0:
            # This fixed lead came from the first study. The new screen cannot replace it.
            index, k, h = 2 * WIDTH + 41, 2, 0
            diagnostic = False
        else:
            index, k, h = map(
                int, np.unravel_index(np.argmax(np.where(valid, score, -np.inf)), score.shape)
            )
        f, s = features[h]
        p = (index, k, h)
        value = float(bank[index, k])
        picked.append(
            {
                "name": NAMES[j],
                "index": index,
                "layer": index // WIDTH,
                "unit": index % WIDTH,
                "level_id": k,
                "level": LEVELS[k],
                "value": value,
                "below": bool(value < stats["low"][index]),
                "above": bool(value > stats["high"][index]),
                "feature": f,
                "sign": s,
                "score": float(score[p]),
                "screen_mean": float(avg[p]),
                "screen_sd": float(sd[p]),
                "stable": float(stable[:, index, k].mean()),
                "diagnostic": diagnostic,
            }
        )
        available[index] = False
    excluded = {*ORIGINAL, *(row["index"] for row in picked)}
    for row in picked:
        row["peers"] = neighbors(stats, row["index"], row["level_id"], excluded)
    return picked
