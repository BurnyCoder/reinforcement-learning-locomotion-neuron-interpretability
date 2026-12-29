"""Geometry and precommitted selection rules for reports/ant-clamp-protocol.md.

Only the original discovery observations enter activation levels and peer ranks.
All IDs are zero-based. Global index = 256 * layer + within-layer neuron.
"""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from locomotion import runtime

ROOT = Path("results/ant-hold")
SAMPLE = runtime.ROOT / "discovery/sample.npz"
MASTER = 20261229
NAMES = ("sideways", "rotation", "delay")
WIDTH = 256
UNITS = WIDTH * 4
WARM, HOLD, FREE = 4, 40, 80
COUNTS = {"screen": 16, "replicate": 128, "bearings": 64, "pilot": 2}
LEVELS = ("zero", "99.5th percentile", "maximum")
MARGINS = (0.5, 30.0, 0.8)


def seeds(split, index):
    """Body and goal seeds are saved even though a fixed-distance goal replaces the first draw."""
    return [
        int(np.random.SeedSequence([MASTER, 901, split, index, s]).generate_state(1)[0]) for s in (0, 1)
    ]


def check_seeds():
    """Compare with the two namespaces for prior natural and paired Ant trials."""
    from locomotion.steering import PHASES

    old = {runtime.seed(k, i) for k, n in runtime.COUNT.items() for i in range(n)}
    for code, n in PHASES.values():
        for i in range(n):
            old.add(int(np.random.SeedSequence([MASTER, code, i]).spawn(1)[0].generate_state(1)[0]))
    new = [seeds(s, i)[0] for s, n in enumerate(COUNTS.values()) for i in range(n)]
    if len(set(new)) != len(new) or old.intersection(new):
        raise ValueError("Body reset collision")


def levels(activity, starts):
    """Inverted weighted empirical CDF. Never interpolate a new activation value."""
    from locomotion.rules import weights

    x = activity.reshape(len(starts), UNITS)
    w = weights(starts)
    value = np.zeros((UNITS, 3), np.float32)
    value[:, 2] = x.max(axis=0)
    for j in range(UNITS):
        idx = np.argsort(x[:, j], kind="stable")
        value[j, 1] = x[idx[np.searchsorted(w[idx].cumsum(), 0.995)], j]
    rms = np.stack(
        [np.sqrt(np.average((x.astype(float) - v) ** 2, axis=0, weights=w)) for v in value.T], axis=1
    )
    return {
        "level": value,
        "rms": rms,
        "positive": np.average(x > 0, axis=0, weights=w),
        "low": x.min(axis=0),
        "high": x.max(axis=0),
    }


def outcome(state, direction):
    """Coordinates follow MuJoCo qpos, including its scalar-first torso quaternion.

    The first column of the rotation matrix gives the world direction of the
    local x axis. See https://mujoco.readthedocs.io/en/2.3.7/programming/simulation.html
    """
    displacement = state[-1, :2] - state[0, :2]
    w, x, y, z = (state[:, 3:7] / np.linalg.norm(state[:, 3:7], axis=1, keepdims=True)).T
    yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    lateral = displacement @ [-direction[1], direction[0]]
    return np.array(
        [
            lateral,
            np.degrees(yaw[-1] - yaw[0]),
            -displacement @ direction,
            np.all(1 - 2 * (x * x + y * y) >= 0),
        ]
    )


def peers(stats, index, level):
    """Match the frequency of activity and typical distance from the level on the same layer."""
    start = index // WIDTH * WIDTH
    s = slice(start, start + WIDTH)
    ranks = rankdata(np.column_stack([stats["positive"][s], stats["rms"][s, level]]), axis=0)
    d = np.sum((ranks - ranks[index - start]) ** 2, axis=1)
    d[index - start] = np.inf
    return (np.argsort(d, kind="stable")[:8] + start).tolist()


def pick(effects, ok, stats):
    """Pick in the specified order. Neither safety nor the uniqueness condition uses replication data."""
    chosen = []
    used = set()
    for j, name in enumerate(NAMES):
        x = effects[:, :, :, j]
        avg = x.mean(0)
        sign = np.where((j != 2) & (avg < 0), -1, 1)
        score = avg * sign - x.std(0, ddof=1)
        available = ~np.isin(np.arange(UNITS), list(used))[:, None]
        eligible = available & ok.all(0) & (avg * sign > 0)
        mask = eligible if eligible.any() else available
        index, k = map(int, np.unravel_index(np.argmax(np.where(mask, score, -np.inf)), score.shape))
        used.add(index)
        chosen.append(
            {
                "name": name,
                "index": index,
                "layer": index // WIDTH,
                "unit": index % WIDTH,
                "level_id": k,
                "level": LEVELS[k],
                "value": float(stats["level"][index, k]),
                "below_minimum": bool(stats["level"][index, k] < stats["low"][index]),
                "sign": int(sign[index, k]),
                "diagnostic": not bool(eligible.any()),
                "score": float(score[index, k]),
                "screen_mean": avg[index, k],
                "screen_sd": x[:, index, k].std(ddof=1),
                "peers": peers(stats, index, k),
            }
        )
    return chosen


def median_id(values):
    """The first nearest start illustrates the typical signed effect, irrespective of how it looks."""
    return int(np.argmin(np.abs(np.asarray(values) - np.median(values))))
