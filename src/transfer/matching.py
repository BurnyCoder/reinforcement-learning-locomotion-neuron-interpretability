"""Frozen physical matching rules from reports/transfer-protocol.md.

Only the original observations may select a pair. Changes below evaluate
what the saved policy does with a supplied hidden response.
"""

import numpy as np
from scipy.stats import rankdata

from .actor import KEYS
from .rollout import subsample


def radial(x):
    """Signed outward speed at a nonzero radius, undefined at the target center."""
    radius = np.linalg.norm(x[..., :2], axis=-1)
    dot = (x[..., :2] * x[..., 2:4]).sum(axis=-1)
    speed = np.divide(dot, radius, out=np.full_like(dot, np.nan, dtype=float), where=radius > 0)
    return radius, speed


def pairs(key, obs, sd):
    """Choose one closest eligible pair, breaking exact ties by chronological order."""
    if key not in KEYS:
        raise ValueError(f"Unknown body {key}")
    limit = min(len(obs) - 4, 96) if key == "walker" else len(obs) - 4
    if limit < 6:
        return None
    ids = subsample(limit)
    i, j = np.triu_indices(len(ids), k=1)
    i, j = ids[i], ids[j]
    eligible = (j - i) >= 5
    x = np.asarray(obs, dtype=float)
    a, b = x[i], x[j]
    if key in ("car-ars", "car-ppo"):
        distance = abs(a[:, 0] - b[:, 0])
        eligible &= (
            (a[:, 1] * b[:, 1] < 0)
            & (abs(a[:, 1]) > 0.005)
            & (abs(b[:, 1]) > 0.005)
            & (distance <= 0.03)
        )
    elif key == "pointmass":
        ra, sa = radial(a)
        rb, sb = radial(b)
        distance = abs(ra - rb)
        eligible &= (distance <= 0.035) & (abs(sa - sb) >= 0.002)
    else:
        cols = np.array(
            {"walker": [0, 4, 6, 9, 11], "swimmer": [0, 1, 2], "hopper": [0, 1, 2, 3, 4]}[key]
        )
        cols = cols[sd[cols] > 0]
        if len(cols) == 0:
            return None
        distance = np.sqrt(np.mean(((a[:, cols] - b[:, cols]) / sd[cols]) ** 2, axis=1))
        eligible &= distance <= 0.8
        if key == "swimmer":
            eligible &= np.any(a[:, 6:8] * b[:, 6:8] < 0, axis=1)
        elif key == "hopper":
            eligible &= a[:, 6] * b[:, 6] < 0
        else:
            eligible &= np.any(a[:, [8, 13]] != b[:, [8, 13]], axis=1)
    if not eligible.any():
        return None
    k = int(np.argmin(np.where(eligible, distance, np.inf)))
    return {
        "steps": [int(i[k]), int(j[k])],
        "distance": float(distance[k]),
        "eligible": int(eligible.sum()),
    }


def projection(recipient, donor, command):
    """Positive indicates a movement of the bounded motor command toward the donor's command."""
    recipient = np.asarray(recipient, float)
    direction = np.asarray(donor, float) - recipient
    length = np.linalg.norm(direction)
    if length == 0:
        return np.zeros(np.shape(command)[:-1])
    return (np.asarray(command, float) - recipient) @ (direction / length)


def candidates(values, widths):
    """Discovery-only selection. Store local, zero-based indices."""
    winners = []
    if len(values) != sum(widths) or not np.isfinite(values).all():
        raise ValueError("Invalid discovery projection")
    first = 0
    for layer, width in enumerate(widths):
        here = values[first : first + width]
        j = int(np.argmax(here))
        if here[j] > 0:
            winners.append({"layer": layer, "unit": j, "projection": float(here[j])})
        first += width
    return winners


def ranked_peers(positive, typical):
    """Use the same average-rank distance as the primary Ant screen for every unit."""
    ranks = rankdata(np.column_stack([positive, typical]), axis=0)
    delta = ranks[:, None, :] - ranks[None, :, :]
    d = (delta**2).sum(2)
    np.fill_diagonal(d, np.inf)
    if len(positive) < 9:
        raise ValueError("Fewer than eight possible same-layer peers")
    return np.argsort(d, kind="stable")[:, :8].tolist()
