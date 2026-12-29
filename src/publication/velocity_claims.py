"""Exploratory checks of literal sign orderings in both MountainCar writers.

The ARS IDs and signs were fixed in reports/experiments/car-ars/direction.md at
b50dfdba. PPO uses its own exact grammar. No additional language model is involved.
"""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .heldout import tree_response

DIRECTIONS = {0: 1, 12: 1, 7: -1, 8: -1, 23: 1, 25: 1, 26: 1, 29: 1, 21: -1}


def side_difference(obs, values):
    """Use a single fixed orientation regardless of which visit came first."""
    x = np.asarray(obs, float)
    velocity = x[:, :, 1]
    if not (
        values.shape[:2] == x.shape[:2]
        and x.shape[1:] == (2, 2)
        and np.all(abs(x[:, 0, 0] - x[:, 1, 0]) <= 0.03)
        and np.all(abs(velocity) > 0.005)
        and np.all(velocity.prod(axis=1) < 0)
        and np.isfinite(values).all()
    ):
        raise ValueError("Invalid opposite-pass comparison")
    return (values[:, 0, :] - values[:, 1, :]) * np.sign(velocity[:, :1])


def results(effect, tree, key="car-ars", directions=None):
    """Percentile intervals use entire resets and the same draws across targets."""
    from transfer.actor import stream

    n = len(effect)
    width = {"car-ars": 16, "car-ppo": 128}[key]
    if key == "car-ars":
        directions = DIRECTIONS
    if not directions or any(
        i < 0 or i >= 2 * width or s not in (-1, 1) for i, s in directions.items()
    ):
        raise ValueError("Invalid velocity targets")
    if not n or effect.shape != (n, 2 * width) or tree.shape != (n, width):
        raise ValueError("Incomplete opposite-pass data")
    gen = np.random.default_rng(stream(key, "test", 0, 810))
    draws = gen.integers(n, size=(10000, n))

    def interval(x):
        return np.quantile(x[draws].mean(axis=1), [0.025, 0.975]).tolist()

    out = {}
    for i, sign in sorted(directions.items()):
        delta = sign * effect[:, i]
        score = (1 + np.sign(delta)) / 2
        live = delta != 0
        # A tree predicting the wrong side loses. Either an exact tie in the
        # response or a tied pair of tree predictions yields half credit.
        tree_score = (1 + np.sign(effect[:, i]) * np.sign(tree[:, i])) / 2 if i < width else None
        out[i] = {
            "target": i,
            "sign": sign,
            "ties": int((~live).sum()),
            "accuracy": float(score.mean()),
            "untied": float(score[live].mean()) if live.any() else None,
            "ci": interval(score),
            "delta": float(delta.mean()),
            "delta_ci": interval(delta),
            "tree": float(tree_score.mean()) if tree_score is not None else None,
        }
    return out


def evaluate(folder, edits):
    """Check all paired states and activations against the untouched trajectory."""
    from transfer.ruleset import panel

    trials = read(folder / "test/summary.json")
    hidden, observations = [], []
    if (
        folder.name not in ("car-ars", "car-ppo")
        or edits["planned"] != len(edits["files"])
        or len(edits["missing"]) + edits["matched"] != edits["planned"]
    ):
        raise ValueError("Unexpected trial count")
    widths = read(folder / "rules/summary.json")["widths"]
    directions = None
    if folder.name == "car-ppo":
        from .ppo_velocity import selection

        directions = selection(folder)
    for i in range(edits["planned"]):
        path = folder / "edits/test" / f"start_{i:03d}.npz"
        if fingerprint(path) != edits["files"][path.name]:
            raise ValueError("Changed matched observations")
        with np.load(path, allow_pickle=False) as pair:
            if int(pair["index"]) != i or bool(pair["matched"]) != (i not in edits["missing"]):
                raise ValueError("Inconsistent match")
            if not pair["matched"]:
                continue
            name = f"actor/{i:04d}.npz"
            raw = folder / "test" / name
            if fingerprint(raw) != trials["files"][name]:
                raise ValueError("Changed original trip")
            with np.load(raw, allow_pickle=False) as trip:
                t = pair["times"]
                joint = np.column_stack([trip[f"h{k}"][t] for k in range(len(widths))])
                np.testing.assert_array_equal(pair["hidden"], joint)
                np.testing.assert_array_equal(pair["obs"], trip["obs"][t])
            observations.append(pair["obs"])
            hidden.append(pair["hidden"])
    obs = np.stack(observations)
    h = np.vstack(hidden)
    layers = np.split(h, np.cumsum(widths)[:-1], axis=1)
    z = panel(folder, folder.name, {f"h{k}": b for k, b in enumerate(layers)})
    rules = [t for k in range(len(widths)) for t in read(folder / f"rules/layer-{k}.json")["rules"]]
    fitted = np.column_stack([tree_response(t, obs.reshape(-1, 2)) for t in rules])
    effects = side_difference(obs, z.reshape(len(obs), 2, -1))
    trees = side_difference(obs, fitted.reshape(len(obs), 2, -1))
    rows = results(effects, trees, folder.name, directions)
    return {
        "pairs": len(obs),
        "rows": list(rows.values()),
        "agent": folder.name,
        "total": 2 * sum(widths),
    }


def describe(report, data):
    """Separate the manual subset from the full registered language score."""
    selection = (
        "After seeing some examples and before opening the test, a fixed grammar "
        "selected complete velocity predictions in the first rule field."
        if data["agent"] == "car-ppo"
        else "After seeing Qwen’s examples and before opening the test we manually selected unqualified velocity rules."
    )
    report.text(
        f"Exploratory direction check on {data['pairs']} opposite passes. {selection} "
        f"The selection covered {len(data['rows'])} of {data['total']} targets. "
        "The table gives the predicted side, fraction correct with half credit for ties, "
        "uncorrected 95% reset intervals and the tree’s ordering accuracy for native targets. "
        "Mixed targets use the writer’s original rotated panel. The IDs are from the complete "
        "writer list. This checks only one ordering in selected statements."
    )
    report.table(
        ["ID", "Panel", "Larger", "Ties", "Correct", "95% interval", "Tree"],
        [
            [
                str(a["target"]),
                "Native" if a["tree"] is not None else "Mixed",
                "Right" if a["sign"] > 0 else "Left",
                str(a["ties"]),
                f"{a['accuracy']:.1%}",
                " to ".join(f"{p:.1%}" for p in a["ci"]),
                "—" if a["tree"] is None else f"{a['tree']:.1%}",
            ]
            for a in data["rows"]
        ],
    )
    report.table(
        ["ID", "Untied accuracy", "Mean signed gap", "Low 95%", "High 95%"],
        [
            [
                str(a["target"]),
                "—" if a["untied"] is None else f"{a['untied']:.1%}",
                *[f"{v:+.4f}" for v in (a["delta"], *a["delta_ci"])],
            ]
            for a in data["rows"]
        ],
    )
    report.text(
        "The signed gap subtracts the standardized response on the other pass from the one "
        "on the predicted side. The ordering test is descriptive. These statements represent "
        "a selected subset of the explanations. Neither a positive nor a negative result "
        "settles the blind reading question."
    )
