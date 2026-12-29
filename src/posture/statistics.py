"""Fixed primary family and whole-reset paired uncertainty, including negative outcomes."""

import numpy as np

from sustained.design import MASTER, median_id

from .selection import NAMES, THRESHOLDS


def contrasts(values, stable, diagnostic, split):
    """Use one resample for every measurement and paired control. Keep denominator 21."""
    n, m = {6: (128, 3), 7: (64, 1)}[split]
    if values.shape != (n, 7, m) or not np.isfinite(values).all() or stable.shape != (n, 7):
        raise ValueError("Incomplete paired comparisons")
    rng = np.random.default_rng([MASTER, 963, split])
    indices = rng.integers(n, size=(10000, n))
    weights = np.stack([np.bincount(r, minlength=n) for r in indices]) / n
    draws = (weights @ values.reshape(n, -1)).reshape(10000, 7, m)
    quantiles = np.quantile(draws, [0.025, 0.975, 0.05 / 21], axis=0)
    rows = []
    for j, name in enumerate(NAMES):
        tests = []
        for k, ctrl in enumerate(("original", "peers", "random")[:m]):
            x = values[:, j, k]
            lo, hi, bound = quantiles[:, j, k]
            cutoff = THRESHOLDS[j] if k == 0 else 0
            tests.append(
                {
                    "control": ctrl,
                    "mean": x.mean(),
                    "ci": [lo, hi],
                    "lower": bound,
                    "positive": float((x > 0).mean()),
                    "threshold": cutoff,
                    "passed": bool(bound > cutoff),
                }
            )
        rate = float(stable[:, j].mean())
        ok = (rate >= 0.9 or j == 6) and not diagnostic[j] and all(t["passed"] for t in tests)
        rows.append(
            {
                "name": name,
                "tests": tests,
                "stable": rate,
                "passed": bool(ok) if split == 6 else None,
                "example": median_id(values[:, j, 0]),
            }
        )
    return rows
