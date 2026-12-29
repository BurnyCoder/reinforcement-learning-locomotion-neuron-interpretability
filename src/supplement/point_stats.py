"""Frozen contrasts for the independent directional replication of PointMass."""

import numpy as np

from .point_design import DRAWS, HOLD, RADIUS, SIZES, angle


def test_pair(shift, peer, random, directions):
    """Use one set of bootstrap counts for the six projections and the angle of means."""
    n = SIZES["replicate"]
    if any(v.shape != (n, 2, 2) or not np.isfinite(v).all() for v in (shift, peer, random)):
        raise ValueError("Incomplete paired shifts")
    target = np.asarray(directions, float)
    if target.shape != (2, 2) or not np.allclose(
        np.linalg.norm(target, axis=-1), 1.0, rtol=0, atol=1e-10
    ):
        raise ValueError("Directions must be two frozen unit vectors")
    rng = np.random.default_rng([20261229, 962])
    index = rng.integers(n, size=(10000, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in index]) / n
    projection = np.sum(shift * target, axis=2)
    offsets = np.abs(projection - np.median(projection, axis=0)).sum(axis=1)
    tests = []

    def append(label, value, draws, threshold):
        lo, hi, bound = np.quantile(draws, [0.025, 0.975, 0.05 / 7])
        tests.append(
            {
                "label": label,
                "mean": float(value),
                "ci": [lo, hi],
                "lower": bound,
                "threshold": threshold,
                "passed": bool(bound > threshold),
            }
        )

    for j in (0, 1):
        for label, ctrl, threshold in (
            ("original", np.zeros_like(shift), RADIUS),
            ("peers", peer, 0),
            ("random", random, 0),
        ):
            delta = projection[:, j] - ctrl[:, j] @ target[j]
            append(f"{j}-{label}", delta.mean(), weights @ delta, threshold)
    average = shift.mean(axis=0)
    resampled = (weights @ shift.reshape(n, 4)).reshape(-1, 2, 2)
    append("angle", angle(average), angle(resampled), 60.0)
    return {
        "pass": all(t["passed"] for t in tests),
        "tests": tests,
        "example": int(offsets.argmin()),
        "projection": projection,
        "mean_shift": average,
    }


def summarize(state, outside, errors, chosen):
    """Count all starts in every arm. Pool directions only within the assigned control sets."""
    # State 0 is before intervention. Position at index HOLD is after the last edit.
    initial = state[:, 0, 0, :2]
    at = state[:, :, HOLD, :2]
    last = state[:, :, -1, :2]
    block = 1 + 2 * DRAWS
    n = len(initial)
    if state.shape[1] != 1 + 2 * block:
        raise ValueError("Missing or repeated arms in the sustained experiment")
    active = 1 + np.arange(2) * block
    offsets = at - at[:, :1]
    result = test_pair(
        offsets[:, active],
        np.stack([offsets[:, i + 1 : i + 1 + DRAWS].mean(axis=1) for i in active], axis=1),
        np.stack([offsets[:, i + 1 + DRAWS : i + block].mean(axis=1) for i in active], axis=1),
        [x["direction"] for x in chosen],
    )
    result.update(
        n=n,
        initial_in=float(np.mean(np.linalg.norm(initial, axis=1) <= RADIUS)),
        command_count=int(np.prod(state.shape[:2]) * (state.shape[2] - 1)),
        max_norm_error=errors.max(),
    )
    groups = {"original": [0]}
    for j, i in enumerate(active):
        groups.update(
            {
                f"{j}-hold": [i],
                f"{j}-peers": range(i + 1, i + 1 + DRAWS),
                f"{j}-random": range(i + 1 + DRAWS, i + block),
            }
        )
    result["arms"] = {
        name: {
            "at": float(np.mean(np.linalg.norm(at[:, ix], axis=2) <= RADIUS)),
            "after": float(np.mean(np.linalg.norm(last[:, ix], axis=2) <= RADIUS)),
            "outside": float(outside[:, ix].mean()),
            "release_distance": float(np.linalg.norm(offsets[:, ix], axis=2).mean()),
            "residual": float(np.linalg.norm(last[:, ix] - last[:, :1], axis=2).mean()),
        }
        for name, ix in groups.items()
    }
    return result
