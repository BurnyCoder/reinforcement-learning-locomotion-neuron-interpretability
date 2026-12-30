"""Describe the frames that a fixed grid misses, conditional on the saved trips.

This is never an input to model fitting or selection. The reference level and
unit list are the original ones. The comparison only moves the interior frames.
"""

from collections import Counter
from math import comb

import numpy as np


def capture(length, budget, changes, endpoint):
    """Probability of detecting a change after retaining the original endpoints.

    There are C(M, k) equally likely subsets of k interior positions. Exactly
    C(M - changes, k) miss all changes if neither endpoint is informative.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html
    https://docs.python.org/3/library/math.html#math.comb
    """
    if not (length >= 1 and min(2, length) <= budget <= length and 0 <= changes <= length):
        raise ValueError("Invalid number of frames")
    if endpoint:
        if not changes:
            raise ValueError("Endpoint change is missing from total")
        return 1.0
    if not changes:
        return 0.0
    m, k = length - 2, budget - 2
    if changes > m:
        raise ValueError("Change count exceeds available interior")
    total = comb(m, k)
    return (total - comb(m - changes, k)) / total


def timing(paths, indices, reference, j):
    """Retain every changed frame count, not just the first observed example."""
    hits = Counter()
    gaps = Counter()
    grid = first = 0
    random = 0.0
    for x, ix in zip(paths, indices, strict=True):
        if ix[0] != 0 or ix[-1] != len(x) - 1 or np.any(np.diff(ix) <= 0):
            raise ValueError("Invalid fixed sampling grid")
        changed = x[:, j] != reference[j]
        frames = np.flatnonzero(changed)
        hits.update(frames.tolist())
        if len(ix) > 1:
            stop = int(ix[1])
            gaps[stop] += 1
            first += int(changed[1:stop].sum())
        grid += int(changed[ix].any())
        random += capture(len(x), len(ix), len(frames), changed[0] or changed[-1])
    return {
        "index": int(j),
        "grid": grid,
        "random": random,
        "first_gap": first,
        "gaps": [list(pair) for pair in sorted(gaps.items())],
        "hits": [list(pair) for pair in sorted(hits.items())],
    }
