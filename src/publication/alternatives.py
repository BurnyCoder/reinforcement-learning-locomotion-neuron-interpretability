"""Offline checks for the Ant rule-family comparison. No fitting or policy execution."""

import numpy as np
from threadpoolctl import threadpool_limits

from locomotion.runtime import read, seed

from .primary_audit import audit_intervals, trip_energy


def formula(x, record):
    """Independent evaluation from original-scale coefficients. Never evaluate text as code."""
    n = x.shape[1]
    result = np.full(len(x), record["bias"], dtype=float)
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    for index, coefficient in record["terms"]:
        if not 0 <= index < 2 * n + len(pairs):
            raise ValueError("Invalid feature ID")
        if index < n:
            z = x[:, index]
        elif index < 2 * n:
            z = abs(x[:, index - n])
        else:
            i, j = pairs[index - 2 * n]
            z = x[:, i] * x[:, j]
        result += coefficient * z
    return result


def shared_energy(native, all_bases):
    """With a shared design, unconstrained least squares commutes with any orthogonal map.

    If H is the fitted linear smoother, (Y-HY)Q has the same row norms
    as Y-HY for Q orthogonal. Apply this to test residuals for every trip.
    """
    diff = abs(all_bases - native[:, None, :])
    relative = diff / np.maximum(np.abs(native[:, None, :]), 1e-12)
    if not np.all(np.isfinite(relative)) or relative.max() > 1e-8:
        raise ValueError("Rotating responses changed a theoretically invariant error")
    return float(relative.max())


def variances(x, starts, q):
    """Rotations preserve total variance but can redistribute it between correlated axes."""
    weight = 1 / np.bincount(starts)[starts]
    v = x @ q if q is not None else x
    centered = v - np.average(v, axis=0, weights=weight)
    return np.average(centered**2, axis=0, weights=weight)


def complexity(mse, nodes, selected, tolerance):
    """Constant, first term or both terms. Allowance is specific to the response."""
    if np.any(np.diff(nodes, axis=0) <= 0) or nodes.max() > 15 or not np.isfinite(mse).all():
        raise ValueError("Invalid search cost or validation loss")
    expected = np.argmax(mse <= mse.min(0) + tolerance + 1e-12, axis=0)
    if not np.array_equal(selected, expected):
        raise ValueError("The chosen rule was not the smallest admissible expression")
    return {
        "count": np.bincount(selected, minlength=3).tolist(),
        "validation": mse.mean(axis=1).tolist(),
        "cost": nodes.mean(axis=1).tolist(),
    }


def _verify_native(root, record, losses):
    """Check all validation choices, then replay full precision native formulas on test data."""
    with np.load(root / "test/sample.npz") as sample:
        x, h, starts = (sample[k] for k in ("obs", "h", "start"))
    summary = []
    for layer, count in enumerate(record["active_per_layer"]):
        source = read(root / f"rules/layer-{layer}.json")
        units = read(root / f"secondary/layer-{layer}.json")["units"]
        keep = [i for i, sd in enumerate(source["std"]) if sd > 0]
        if len(keep) != count or keep != [u["unit"] for u in units if not u["constant"]]:
            raise ValueError("The formula list is missing coordinates")
        for i, u in enumerate(units):
            if u["constant"] and (u["terms"] or u["bias"] != source["mean"][i]):
                raise ValueError("Invalid constant rule")
        guess = np.stack([formula(x, units[i]) for i in keep], axis=1)
        error = (h[:, layer, keep] - guess) / np.asarray(source["std"])[keep]
        np.testing.assert_allclose(
            trip_energy(error, starts), losses["symbolic"][layer, 0], atol=1e-9, rtol=1e-9
        )
        with np.load(root / f"secondary/basis-{layer}-0.npz") as bank:
            summary.append(
                complexity(
                    bank["validation_mse"],
                    bank["nodes"],
                    bank["selected"],
                    record["validation_tolerance"],
                )
            )
    return summary


@threadpool_limits.wrap(limits=1)
def verify(root, record):
    """Cross-check primary overlap, controls, alternative scores and every paired interval."""
    with np.load(root / "secondary/comparison.npz") as f:
        loss = dict(f)
    banks = 1 + record["rotations"]
    with np.load(root / "rules/comparison.npz") as primary:
        np.testing.assert_allclose(loss["base"], primary["base"])
        np.testing.assert_allclose(
            loss["depth3"], primary["loss"][:, :banks, :], rtol=1e-10, atol=1e-10
        )
    residual = shared_energy(loss["linear"][:, 0], loss["linear"])
    shared_energy(loss["base"], loss["discovery_mean"])
    audit = {}
    for method, summary in record["comparisons"].items():
        audit[method] = audit_intervals(loss["base"], loss[method], summary)
    from scipy.stats import ortho_group

    with np.load(root / "discovery/sample.npz") as discovery:
        h, start = discovery["h"], discovery["start"]
    for i in range(len(loss["base"])):
        stats = read(root / f"rules/layer-{i}.json")
        sd = np.array(stats["std"])
        keep = sd > 0
        x = (h[:, i] - stats["mean"])[:, keep] / sd[keep]
        for j in range(banks):
            q = (
                ortho_group.rvs(
                    x.shape[1], random_state=np.random.default_rng(seed("discovery", i, 99 + j))
                )
                if j
                else None
            )
            v = variances(x, start, q)
            np.testing.assert_allclose(v.sum(), x.shape[1], atol=1e-10)
            with np.load(root / f"secondary/basis-{i}-{j}.npz") as f:
                for method in audit:
                    np.testing.assert_array_equal(loss[method][i, j], f[method])
                complexity(
                    f["validation_mse"], f["nodes"], f["selected"], record["validation_tolerance"] * v
                )
    random = record["first_layer_random_relu"]
    scores = 1 - loss["random_loss"].sum(1) / loss["random_base"].sum(1)
    np.testing.assert_allclose(scores, random["bank_scores"])
    np.testing.assert_allclose(random["native"] - scores.mean(), random["delta"])
    backgrounds(root, loss, random)
    paths = _verify_native(root, record, loss)
    return {
        "verified": True,
        "paths": paths,
        "layer_intervals": audit,
        "linear_max_relative_error": residual,
    }


def backgrounds(root, loss, random):
    """Rebuild the first-layer contrast, preserving the distinct random-control denominators."""
    native = loss["depth3"][0, 0]
    denom = loss["base"][0]
    n, k = len(native), len(loss["random_base"])
    for i in range(k):
        with np.load(root / f"secondary/random-relu-{i}.npz") as b:
            np.testing.assert_array_equal(b["base"], loss["random_base"][i])
            np.testing.assert_array_equal(b["loss"], loss["random_loss"][i])
            np.testing.assert_array_equal(abs(b["positive"] - b["target"]), loss["frequency_gaps"][i])
    np.testing.assert_allclose(loss["frequency_gaps"].mean(), random["mean_abs_frequency_gap"])
    np.testing.assert_allclose(1 - native.sum() / denom.sum(), random["native"])
    rng = np.random.default_rng(seed("test", 0, 311))
    replicas = []
    for _ in range(100):
        counts = rng.multinomial(n, [1 / n] * n, size=100)
        bank = rng.multinomial(k, [1 / k] * k, size=100)
        control = (counts @ loss["random_loss"].T) / (counts @ loss["random_base"].T)
        delta = control - ((counts @ native) / (counts @ denom))[:, None]
        replicas.extend(np.einsum("ib,ib->i", delta, bank) / k)
    np.testing.assert_allclose(np.percentile(replicas, [2.5, 97.5]), random["ci"])
