"""Prespecified paired estimates and deterministic selection for one-layer MountainCar."""

from functools import lru_cache

import numpy as np
from scipy.stats import beta

from locomotion.runtime import COUNT


@lru_cache(maxsize=6)
def draws(split, n):
    """Reuse the same start indices for every outcome in a panel, including controls."""
    if n <= 0 or n > COUNT[split]:
        raise ValueError("Invalid panel size")
    rng = np.random.default_rng([20261229, 1604, list(COUNT).index(split), n])
    return rng.integers(n, size=(10000, n))


def estimate(values, split):
    """The middle two endpoints are one-sided limits. The outer two are descriptive."""
    a = np.asarray(values, float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Expected one finite contrast per start")
    boot = a[draws(split, len(a))].mean(axis=1)
    lo, lower, upper, hi = np.quantile(boot, [0.025, 0.05, 0.95, 0.975])
    return {
        "mean": float(a.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "interval": [float(lo), float(hi)],
    }


def lower_success(gain, loss, n):
    """Bonferroni lower bound using Clopper-Pearson limits on discordant probabilities."""
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    if n <= 0 or gain < 0 or loss < 0 or gain + loss > n:
        raise ValueError("Invalid paired outcomes")
    low = 0.0 if gain == 0 else beta.ppf(0.025, gain, n - gain + 1)
    high = 1.0 if loss == n else beta.ppf(0.975, loss + 1, n - loss)
    return float(low - high)


def summarize(rows, reference, split, cost, baseline):
    """Evaluate absolute success, paired differences and both intervention directions."""
    n = COUNT[split]
    if len(rows) != n or len(reference) != n:
        raise ValueError("Incomplete paired evaluation")

    def vector(items, k):
        return np.array([r[k] for r in items], float)

    delta = vector(rows, "hit") - vector(reference, "hit")
    gains, losses = int((delta == 1).sum()), int((delta == -1).sum())
    bound = lower_success(gains, losses, n)
    out = {
        "cost": cost,
        "starts": n,
        "hits": int(vector(rows, "hit").sum()),
        "gains": gains,
        "losses": losses,
        "success_lower": bound,
        "success_diff": estimate(delta, split),
        "failed": [],
    }
    for k in ("error", "steps", "score"):
        out[k] = estimate(vector(rows, k), split)
        if k != "error":
            out[k + "_diff"] = estimate(vector(rows, k) - vector(reference, k), split)
    if cost["total"] >= baseline:
        out["failed"].append("size")
    if bound <= -0.05:
        out["failed"].append("success")
    if out["error"]["upper"] >= 0.05:
        out["failed"].append("error")
    for k in ("projection", "delay"):
        panel = []
        for r, base in zip(rows, reference, strict=True):
            if (
                len(r[k]) != len(base[k])
                or len(r[k]) != len(r["projection"])
                or len(r[k]) not in (0, 2)
            ):
                raise ValueError("Incomplete or mismatched directional panel")
            if r[k]:
                panel.append((np.mean(r[k]), np.mean(base[k])))
        out["matches"] = len(panel)
        if not panel:
            out[k] = None
            out["failed"].append(k)
            continue
        a, b = np.asarray(panel).T
        out[k] = estimate(a, split)
        out[k + "_diff"] = estimate(a - b, split)
        if out[k]["lower"] <= 0:
            out["failed"].append(k)
        if estimate(b, split)["lower"] <= 0:
            out["failed"].append("original_" + k)
    return out


def choose(records, group=None, width=None):
    """Exclude diagnostic edits from selection. Preserve curve enumeration for exact ties."""

    def criterion(item):
        rec = item[1]
        cost = rec["cost"]
        error = rec["error"]["mean"]
        if rec["failed"]:
            return (len(rec["failed"]), error, cost["total"])
        return (0, cost["total"], cost["original"], error)

    allowed = ("partial", "fit") if group is None else (group,)
    pool = [
        (name, r)
        for name, r in records.items()
        if name.split("-")[0] in allowed and not (group == "partial" and name == f"partial-{width:02d}")
    ]
    return min(pool, key=criterion)[0]
