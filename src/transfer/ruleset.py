"""Numerical transfer comparisons with the Ant rule budgets.

Every column fits a separate CART. Validation chooses symbolic size and never
refits coefficients. Archived formulas use unnormalized sensor units.
See reports/transfer-protocol.md and src/locomotion/secondary.py.
"""

import numpy as np
from scipy.stats import ortho_group
from threadpoolctl import threadpool_limits

from locomotion import rules, secondary
from locomotion.freeze import fingerprint
from locomotion.language import pin
from locomotion.runtime import log, read, save_json, save_npz
from publication.alternatives import formula, shared_energy
from publication.heldout import per_neuron, tree_response
from publication.primary_audit import audit_intervals, trip_energy

from .actor import stream
from .tasks import FEATURES
from .trials import sample

BANKS = rules.ROTATIONS
ALTERNATIVES = secondary.BANKS


def rotation(key, n, layer, index):
    """Keep distinct directions for different controllers and different layers."""
    rng = np.random.default_rng(stream(key, "discovery", layer, 100 + index))
    if n < 2:
        return np.eye(n) * rng.choice([-1, 1])
    return ortho_group.rvs(n, random_state=rng)


def _term(index, names):
    """Map the same ordered dictionary used in Ant to the actual observations."""
    width = len(names)
    if index < width:
        return names[index]
    if index < 2 * width:
        return f"abs({names[index - width]})"
    a, b = np.triu_indices(width)
    j = index - 2 * width
    return f"{names[a[j]]} * {names[b[j]]}"


def _records(fit, stats, names, active, linear):
    """Persist all validation errors and the exact physical coefficients of the selected rule."""
    out = [
        {
            "unit": i,
            "constant": True,
            "formula": str(float(v)),
            "terms": [],
            "bias": float(v),
            "nodes": 1,
        }
        for i, v in enumerate(stats["mean"])
    ]
    for j, i in enumerate(active):
        sd, mu = stats["std"][i], stats["mean"][i]
        n = fit["selected"][j]
        bias = float(mu + sd * fit["bias"][n, j])
        parts = [[int(fit["terms"][k, j]), float(sd * fit["coef"][n, k, j])] for k in range(n)]
        expr = f"{bias:.7g}" + "".join(
            f" {weight:+.7g} * {_term(term, names)}" for term, weight in parts
        )
        out[i] = {
            "unit": int(i),
            "constant": False,
            "formula": expr,
            "terms": parts,
            "bias": bias,
            "nodes": fit["nodes"][n, j],
            "path_nodes": fit["nodes"][:, j],
            "validation_mse": fit["validation_mse"][:, j],
            "linear_bias": mu + sd * linear[0, j],
            "linear_weights": sd * linear[1:, j],
        }
    return out


def _design(data):
    """Widen inputs before computing products, preserving exact representable observations."""
    return data["obs"].astype(np.float64, copy=False)


def _targets(data, layer, stats):
    """Exclude discovery-constant neurons from H1 and rotation without dropping their records."""
    return rules.standardized(data[f"h{layer}"], stats)[:, stats["std"] > 0]


def _predictor(record, obs):
    """Return all standardized varying predictions from the stored trees in unit order."""
    return np.column_stack([tree_response(t, obs) for t in record["rules"] if t is not None])


@threadpool_limits.wrap(limits=1)
def fit(root, key, actor, jobs):
    """Fit the native rules using only discovery and validation data."""
    out = root / "rules"
    d, v = (sample(root, name) for name in ("discovery", "validation"))
    start = d["start"]
    x, xv = _design(d), _design(v)
    widths = read(root / "discovery/summary.json")["widths"]
    if actor and list(actor.widths) != widths:
        raise ValueError("Unexpected policy widths")
    summary = {
        "key": key,
        "widths": widths,
        "varying": [],
        "signed_permutation": True,
        "inverse": True,
        "actor_verified": actor is not None,
        "complete": False,
    }
    w, wv = rules.weights(start), rules.weights(v["start"])
    for layer, width in enumerate(widths):
        stats = rules.statistics(d[f"h{layer}"], start)
        active = np.flatnonzero(stats["std"] > 0)
        if not len(active):
            raise ValueError("H1 has an empty layer. Inspect the archived pilot before inference")
        a, b = (_targets(split, layer, stats) for split in (d, v))
        fitted, pred = rules.fit(x, a, x, start, jobs)
        trees = [None] * width
        for i, tree in zip(active, fitted, strict=True):
            trees[i] = rules._encode(tree)
        expr = secondary.symbolic(x, a, w, xv, b, wv)
        linear = secondary.linear_fit(x, a, w)
        rows = _records(expr, stats, FEATURES[key], active, linear)
        path = out / f"layer-{layer}.json"
        save_json(path, {**stats, "rules": trees, "formulas": rows, "fields": FEATURES[key]})
        saved = read(path)
        np.testing.assert_array_equal(_predictor(saved, x), pred)
        replay = np.column_stack([formula(xv, saved["formulas"][i]) for i in active])
        expected = stats["mean"][active] + stats["std"][active] * secondary.evaluate(expr, xv)
        np.testing.assert_allclose(replay, expected, atol=1e-10, rtol=1e-9)
        _, flipped = rules.fit(x, -a[:, ::-1], x, start, jobs)
        np.testing.assert_allclose(flipped, -pred[:, ::-1], atol=1e-9)
        q = rotation(key, len(active), layer, 0)
        np.testing.assert_allclose((a @ q) @ q.T, a, atol=1e-10)
        if actor:
            for j in range(min(32, len(a))):
                edited = d[f"h{layer}"][j].copy()
                edited[active] = ((a[j] @ q) @ q.T) * stats["std"][active] + stats["mean"][active]
                _, command = actor.resume(layer, edited)
                np.testing.assert_allclose(command, d["action"][j], atol=1e-6, rtol=0)
        summary["varying"].append(len(active))
        save_json(root / "status.json", {"phase": "fit", "done": layer + 1, "planned": len(widths)})
        log(
            f"{key} layer {layer} fitted {len(active)} variable and {width - len(active)} constant rules"
        )
    summary["complete"] = True
    save_json(out / "summary.json", summary)
    return summary


def _stats(record):
    return {k: np.asarray(record[k]) for k in ("mean", "std", "low", "high", "positive")}


def panel(root, key, data):
    """Writer and reader inventory. Placeholder constants occur in both halves."""
    summary = read(root / "rules/summary.json")
    if summary["key"] != key or not summary["complete"]:
        raise ValueError("Different or incomplete fitted policy")
    native, control = [], []
    for layer in range(len(summary["widths"])):
        stats = _stats(read(root / f"rules/layer-{layer}.json"))
        valid = stats["std"] > 0
        y = rules.standardized(data[f"h{layer}"], stats)
        rotated = y.copy()
        rotated[:, valid] = y[:, valid] @ rotation(key, valid.sum(), layer, 0)
        native.append(y)
        control.append(rotated)
    return np.column_stack([*native, *control])


def _losses(root, key, d, v, t, layer, bank, record, stats, jobs):
    """Cache per-start errors by method for this fixed basis."""
    x, xv, xt = (_design(a) for a in (d, v, t))
    z, zv, truth = (_targets(a, layer, stats) for a in (d, v, t))
    w, wv = rules.weights(d["start"]), rules.weights(v["start"])
    if bank:
        q = rotation(key, z.shape[1], layer, bank - 1)
        z, zv, truth = z @ q, zv @ q, truth @ q
        main = secondary.tree_predictions(x, z, w, xt, 3, jobs)
    else:
        main = _predictor(record, xt)
    values = {"depth3": trip_energy(truth - main, t["start"])}
    if bank <= ALTERNATIVES:
        for depth in (2, 4):
            pred = secondary.tree_predictions(x, z, w, xt, depth, jobs)
            values[f"depth{depth}"] = trip_energy(truth - pred, t["start"])
        if bank:
            m = secondary.symbolic(x, z, w, xv, zv, wv)
            expr = secondary.evaluate(m, xt)
            beta = secondary.linear_fit(x, z, w)
            linear = beta[0] + xt @ beta[1:]
        else:
            active = stats["std"] > 0
            rows = [r for r in record["formulas"] if not r["constant"]]

            def scale(a):
                return (a - stats["mean"][active]) / stats["std"][active]

            expr = scale(np.column_stack([formula(xt, u) for u in rows]))
            linear = scale(
                np.stack([u["linear_bias"] for u in rows])
                + xt @ np.column_stack([u["linear_weights"] for u in rows])
            )
        values["linear"] = trip_energy(truth - linear, t["start"])
        values["symbolic"] = trip_energy(truth - expr, t["start"])
        values["mean"] = trip_energy(truth, t["start"])
    return values


def _by_unit(layer, record, stats, t):
    """Evaluate native rules against each unit's own held-out denominator."""
    truth = _targets(t, layer, stats)
    pred = _predictor(record, _design(t))
    skill, _ = per_neuron(truth, pred, t["start"])
    out = []
    j = 0
    for i, sd in enumerate(stats["std"]):
        out.append(
            {
                "layer": layer,
                "unit": i,
                "constant": bool(sd == 0),
                "test_skill": skill[j] if sd else None,
                "test_variable": bool(np.ptp(t[f"h{layer}"][:, i]) > 0),
            }
        )
        j += int(sd > 0)
    return out


@threadpool_limits.wrap(limits=1)
def compare(root, key, jobs):
    """Crossed bootstrap over held-out resets and rotation banks. Keep all descriptive effects."""
    out = root / "score"
    summary = read(root / "rules/summary.json")
    if summary["key"] != key or not summary["complete"]:
        raise ValueError("Wrong saved policy")
    splits = ("discovery", "validation", "test")
    d, v, t = (sample(root, s) for s in splits)
    source = [root / s / "sample.npz" for s in splits] + sorted((root / "rules").glob("layer-*.json"))
    pin(
        out / "inputs.json",
        {
            "key": key,
            "hashes": [fingerprint(p) for p in source],
            "primary": BANKS,
            "secondary": ALTERNATIVES,
        },
    )
    by_layer = []
    units = []
    base = []
    for layer in range(len(summary["widths"])):
        record = read(root / f"rules/layer-{layer}.json")
        stats = _stats(record)
        base.append(trip_energy(_targets(t, layer, stats), t["start"]))
        units.extend(_by_unit(layer, record, stats, t))
        results = []
        for bank in range(BANKS + 1):
            path = out / f"basis-{layer}-{bank}.npz"
            if not path.exists():
                save_npz(path, **_losses(root, key, d, v, t, layer, bank, record, stats, jobs))
            with np.load(path) as f:
                results.append(dict(f))
            log(f"{key} scored layer {layer}, bank {bank}/{BANKS}")
            save_json(
                root / "status.json",
                {
                    "phase": "score",
                    "done": layer * (BANKS + 1) + bank + 1,
                    "planned": len(summary["widths"]) * (BANKS + 1),
                },
            )
        by_layer.append({k: np.stack([b[k] for b in results if k in b]) for k in results[0]})
    base = np.stack(base)
    losses = {k: np.stack([values[k] for values in by_layer]) for k in by_layer[0]}
    shared_energy(losses["linear"][:, 0], losses["linear"])
    shared_energy(base, losses["mean"])
    save_npz(out / "comparison.npz", base=base, **losses)
    scores = {}
    for name, value in losses.items():
        rec = rules.intervals(base, value)
        rec["audit"] = audit_intervals(base, value, rec)
        scores[name] = rec
    result = {
        "key": key,
        "primary": scores.pop("depth3"),
        "secondary": scores,
        "units": units,
        "widths": summary["widths"],
        "varying": summary["varying"],
        "complete": True,
    }
    save_json(out / "summary.json", result)
    return result
