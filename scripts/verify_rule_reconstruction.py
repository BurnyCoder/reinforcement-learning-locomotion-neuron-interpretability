"""Independent CART and field checks from archived parameters. No new fits or inference.

Read reports/transfer-protocol.md and reports/field-protocol.md for the estimands.
The numerical primitives are shared only with the independent neuron reconstruction.
"""

import json
import re
from pathlib import Path

import numpy as np

from verify_neuron_claims import ANT, TRANSFER, close, h1_interval, inputs, panels, read, tree_values


def check_leaf(tree, values, active, obs, weights, node=0, depth=0):
    """Verify discovery-only leaf mass, depth and squared-error optimum for every native tree.

    https://scikit-learn.org/stable/modules/tree.html#mathematical-formulation
    """
    mass = weights[active].sum()
    if depth > 3 or mass < 0.01 - 1e-12:
        raise ValueError("Invalid tree budget")
    if tree["left"][node] < 0:
        estimate = np.dot(weights[active], values[active]) / mass
        close(estimate, tree["value"][node])
        return mass
    # Compare as doubles after rounding observations to CART's input precision.
    left = obs[:, tree["feature"][node]].astype(float) <= tree["threshold"][node]
    return min(
        check_leaf(tree, values, active & mask, obs, weights, tree[side][node], depth + 1)
        for side, mask in (("left", left), ("right", ~left))
    )


def numerical(root, samples, widths):
    """Verify the transfer error banks and aggregate paired estimates on identical test starts."""
    d, t = samples["discovery"], samples["test"]
    starts = d["start"]
    w = 1.0 / np.bincount(starts)[starts] / len(np.unique(starts))
    raw = d["obs"].astype(np.float32)
    with np.load(root / "score/comparison.npz") as f:
        arrays = dict(f)
    base = arrays.pop("base")
    summary = read(root / "score/summary.json")
    least_mass = 1.0
    for layer, width in enumerate(widths):
        stored = read(root / f"rules/layer-{layer}.json")
        mu, sd = np.array(stored["mean"]), np.array(stored["std"])
        variable = sd > 0
        assert len(stored["rules"]) == width
        predictions = []
        for j, tree in enumerate(stored["rules"]):
            assert (tree is not None) == variable[j]
            if tree is None:
                continue
            # A float64 scalar would otherwise be downcast against the float32 column.
            z = (d[f"h{layer}"][:, j].astype(float) - mu[j]) / sd[j]
            mass = check_leaf(tree, z, np.ones(len(w), dtype=bool), raw, w)
            least_mass = min(least_mass, mass)
            predictions.append(tree_values(tree, t["obs"]))
        y = (t[f"h{layer}"][:, variable] - mu[variable]) / sd[variable]
        for matrix, expected in (
            (y, base[layer]),
            (y - np.column_stack(predictions), arrays["depth3"][layer, 0]),
        ):
            trip = np.bincount(t["start"], weights=np.square(matrix).sum(axis=1)) / np.bincount(
                t["start"]
            )
            close(trip, expected)
        for k in range(33):
            with np.load(root / f"score/basis-{layer}-{k}.npz") as f:
                for method, loss in arrays.items():
                    if k < loss.shape[1]:
                        close(f[method], loss[layer, k])
    methods = {}
    for key, loss in arrays.items():
        archived = summary["primary"] if key == "depth3" else summary["secondary"][key]
        skill = 1 - loss.sum(axis=-1) / base.sum(axis=-1)[:, None]
        close(skill, archived["layer_scores"])
        gap = float(skill[:, 0].mean() - skill[:, 1:].mean())
        close(gap, archived["delta"])
        ci = h1_interval(base, loss)
        close(ci, archived["ci"])
        methods[key] = {"delta": gap, "ci": ci.tolist()}
    return {"minimum_leaf_mass": least_mass, "methods": methods}


def name_gain(signs, selected, widths, labels, ranks):
    """Average over potential donor lists explicitly within each layer.

    Each target keeps its own discovery sign. A donor passes only its list of field names.
    The probability of any given donor under a uniform assignment is 1 / layer width.
    """
    gain = np.empty_like(labels, dtype=float)
    start = 0
    for width in widths:
        group = slice(start, start + width)
        weights = np.zeros((width, ranks.shape[0]))
        for i, ids in enumerate(selected[group]):
            if ids:
                weights[i, ids] = 1 / len(ids)
        # The 0.5 tie term cancels, including for a list with no fields.
        contrast = weights - weights.sum(axis=0) / width
        gain[group] = 0.5 * labels[group] * ((signs[group] * contrast) @ ranks)
        start += width
    return gain


def fields(root, samples):
    """Recreate all literal name lists, covariance directions and per-pair contrasts."""
    folder = Path("results/rule-fields") / root.name
    frozen, report = read(folder / "freeze.json"), read(folder / "summary.json")
    (d, t), (a, y), names, widths = panels(root, samples)
    names = [name.casefold() for name in names]
    selected = []
    for item in read(root / "language/frozen.json")["entries"]:
        text = read(root / f"language/write/{item['target']:04d}.json")["text"]
        rule = json.loads(text)["rule"].casefold() if item["description"] else ""
        tokens = set(re.findall(r"\w+", rule))
        selected.append([i for i, name in enumerate(names) if name in tokens])
    assert selected == frozen["selected"]
    weights = 1.0 / np.bincount(d["start"])[d["start"]]
    x = d["obs"].astype(float)
    covariance = (a - np.average(a, axis=0, weights=weights)).T @ (
        (x - np.average(x, axis=0, weights=weights)) * weights[:, None]
    )
    covariance[np.ptp(a, axis=0) == 0] = 0
    covariance[:, np.ptp(x, axis=0) == 0] = 0
    signs = np.sign(covariance)
    np.testing.assert_array_equal(signs, frozen["signs"])
    first, second = np.asarray(read(root / "language/judge/inputs.json")["rows"]).T
    labels = np.sign(y[first] - y[second]).T
    ranks = np.sign(t["obs"][first] - t["obs"][second]).T
    gain = name_gain(signs, selected, widths * 2, labels, ranks)
    paired = gain.reshape(2, sum(widths), len(first)).mean(axis=1)
    close(paired, report["paired_gains"])
    ids = np.random.default_rng([20261229, 2002, 6, 0]).integers(len(first), size=(10000, len(first)))
    out = {}
    for name, effect in zip(
        ("native", "rotated", "difference"), [*paired, paired[0] - paired[1]], strict=True
    ):
        estimate = report["estimates"][name]
        bounds = np.quantile(effect[ids].mean(axis=1), [0.025, 0.975])
        close(bounds, estimate["ci95"])
        close(effect.mean(), estimate["gain"])
        out[name] = {"gain": float(effect.mean()), "ci": bounds.tolist()}
    return out, widths


def main():
    """Verify the additional contrasts without changing any fitted object or summary."""
    evidence = {}
    for root in (ANT, *(Path("results/transfer") / key for key in TRANSFER)):
        samples = inputs(root)
        diagnostic, widths = fields(root, samples)
        evidence[root.name] = {"fields": diagnostic}
        if root != ANT:
            evidence[root.name].update(numerical(root, samples, widths))
        print(root.name, diagnostic["native"], flush=True)
    path = Path("results/independent/rule_reconstruction.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
