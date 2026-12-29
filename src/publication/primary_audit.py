"""A second implementation of H1 based on the saved per-start error vectors.

No refitting. The crossed bootstrap uses the prospectively fixed stream and
common paired starts described in reports/preregistration.md. The aggregate
skill difference is the primary endpoint. Layer intervals are descriptive.
"""

import numpy as np
from threadpoolctl import threadpool_limits

from locomotion.runtime import seed


def trip_energy(vectors, starts):
    """Mean squared vector norm within each original trip, not pooled across frames."""
    identifiers = np.unique(starts)
    if not np.array_equal(identifiers, np.arange(len(identifiers))):
        raise ValueError("Missing or nonsequential original trip IDs")
    squared = np.einsum("ij,ij->i", vectors, vectors)
    return np.asarray([squared[starts == i].mean() for i in identifiers])


def _check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-11)


@threadpool_limits.wrap(limits=1)
def audit_intervals(base, loss, summary):
    """Form paired per-trip differences before summing instead of subtracting skills."""
    layers, n = base.shape
    banks = loss.shape[1] - 1
    if (
        loss.shape != (layers, 1 + banks, n)
        or summary["starts"] != n
        or summary["rotations"] != banks
        or banks < 1
        or np.any(base < 0)
        or np.any(loss < 0)
        or not np.isfinite(loss).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("Inconsistent error dimensions or invalid energy")
    denom = base.sum(axis=-1)
    if np.any(denom <= 0):
        raise ValueError("Cannot score layer with zero energy")
    scores = 1 - loss.sum(axis=2) / denom[:, None]
    _check(scores, summary["layer_scores"])
    _check(scores[:, 0].mean(), summary["native"])
    _check(scores[:, 1:].mean(), summary["rotated"])
    _check(np.std(scores[:, 1:].mean(0)), summary["rotation_sd"])
    differences = loss[:, 1:, :] - loss[:, :1, :]
    observed = differences.mean(axis=1).sum(axis=1) / denom
    _check(observed.mean(), summary["delta"])

    # Reuse the registered counts, changing the order of arithmetic. Multiplying
    # per-trip gaps by draw counts reproduces explicit sampling with replacement.
    # https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.multinomial.html
    gen = np.random.default_rng(seed("test", 0, 91))
    draws = np.empty((10_000, layers))
    for block in np.split(draws, 100):
        starts = gen.multinomial(n, [1 / n] * n, size=len(block))
        rotation = gen.multinomial(banks, [1 / banks] * banks, size=len(block))
        energy = np.einsum("it,lt->il", starts, base)
        if np.any(energy <= 0):
            raise ValueError("Zero bootstrap energy")
        gap = np.einsum("irt,bt->bir", differences, starts, optimize=True)
        block[:] = np.einsum("bir,br->bi", gap, rotation) / (banks * energy)
    ci = np.percentile(draws.mean(1), [2.5, 97.5])
    _check(ci, summary["ci"])
    layer_ci = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "replicates": len(draws),
        "layers": np.vstack([observed, layer_ci]).T.tolist(),
        "overall": [float(observed.mean()), *ci.tolist()],
    }


def verify_archive(root, summary, energy, errors):
    """Check all rotation files and native trip values before rendering an effect."""
    folder = root / "rules"
    with np.load(folder / "comparison.npz", allow_pickle=False) as rec:
        base, loss = rec["base"], rec["loss"]
    _check(base, energy)
    _check(loss[:, 0], errors)
    for i, stack in enumerate(loss):
        with np.load(folder / f"losses-{i}.npz", allow_pickle=False) as rec:
            _check(stack, rec["loss"])
        for j, values in enumerate(stack[1:]):
            with np.load(folder / f"errors/{i}-{j}.npz", allow_pickle=False) as rec:
                _check(values, rec["error"])
    return audit_intervals(base, loss, summary)
