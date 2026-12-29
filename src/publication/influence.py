"""Descriptive influence checks specified after viewing layer-level H1 estimates.

Use the leave-one-out idea only as a sensitivity summary. These ranges are
neither new confidence limits nor a condition for retaining an observation.
"""

import numpy as np


def influence(energy, loss):
    """Delete the same reset from every method, preserving equal layer weights."""
    actual = loss[:, 1:, :].mean(axis=1) - loss[:, 0, :]
    total = energy.sum(axis=1, keepdims=True)
    remaining = total - energy
    if np.any(remaining <= 0):
        raise ValueError("An omitted trip gives zero comparison energy")
    gap = (actual.sum(axis=1, keepdims=True) - actual) / remaining
    deletion = gap.mean(axis=0)
    return {
        "deleted": deletion.tolist(),
        "range": [float(deletion.min()), float(deletion.max())],
        "layer_range": np.stack((gap.min(axis=1), gap.max(axis=1)), axis=1).tolist(),
        "energy_fraction": (energy / total).max(axis=1).tolist(),
        "largest_start": energy.argmax(axis=1).tolist(),
    }


def unit_concentration(truth, starts, cols, scores):
    """A rare response with a small discovery SD can have large test energy."""
    _, indices, counts = np.unique(starts, return_inverse=True, return_counts=True)
    denom = (truth**2 / counts[indices, None]).sum(axis=0)
    top = int(denom.argmax())
    valid = [score for score in scores if score is not None]
    return {
        "top": int(cols[top]),
        "fraction": float(denom[top] / denom.sum()),
        "median_skill": float(np.median(valid)),
        "below_mean": sum(s < 0 for s in valid),
        "eligible": len(valid),
    }
