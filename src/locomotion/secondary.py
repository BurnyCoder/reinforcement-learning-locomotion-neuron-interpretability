"""Secondary H1 checks for Ant. The primary comparison still uses 32 rotations.

Use the first four H1 rotations for each alternative. These uncertainty estimates
condition on a single checkpoint. They are descriptive and carry no new decision
thresholds. Search two terms greedily and choose the least complex expression
within 0.01 discovery variances of the best validation loss. This is a bounded
library search. See reports/preregistration.md, H1.
"""

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.transform import Rotation
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from . import rules
from .ant import OBS_NAMES
from .language import digest, pin
from .runtime import log, read, save_json, save_npz, seed

BANKS = 4
TOLERANCE = 0.01
DEPTHS = {"depth2": 2, "depth3": 3, "depth4": 4, "no_goal": 3, "body_frame": 3}


def body_frame(x):
    """Express only the observed planar velocity and goal in the torso heading frame.

    The Ant stores a scalar-first quaternion. SciPy normalizes it before rotation.
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html
    """
    result = x.astype(float, copy=True)
    forward = Rotation.from_quat(x[:, [2, 3, 4, 1]]).apply([1, 0, 0])
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    for label in ("vx", "goal_dx"):
        j = OBS_NAMES.index(label)
        a, b = x[:, j], x[:, j + 1]
        result[:, j], result[:, j + 1] = c * a + s * b, -s * a + c * b
    return result


def inputs(x, method):
    """Change explanatory variables only. The frozen policy saw the original goals."""
    if method == "no_goal":
        return x[:, :-2]
    return body_frame(x) if method == "body_frame" else x


def terms(x):
    """Physical dictionary in stable order, including squares and pair interactions.

    Equivalent quadratic terms to sklearn.preprocessing.PolynomialFeatures(2)
    with an added bank of absolute values and an explicit intercept in the fit.
    """
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((x, np.abs(x), x[:, i] * x[:, j]))


def evaluate(model, x, size=None):
    """Replay either a validation path point or the independently selected sizes."""
    return _evaluate_features(model, terms(x), size)


def _evaluate_features(model, features, size):
    """Reuse the dictionary across all three validation path points."""
    selected = model["selected"] if size is None else np.full(len(model["selected"]), size)
    units = np.arange(len(selected))
    # Every sample needs its own row for the in-place additions below.
    result = np.broadcast_to(model["bias"][selected, units], (len(features), len(units))).copy()
    for k in range(2):
        result += features[:, model["terms"][k]] * model["coef"][selected, k, units]
    return result


def symbolic(x, y, w, val_x, val_y, val_w):
    """Two greedy residual-correlation steps with weighted least-squares refitting.

    Batched orthogonal matching pursuit for many target coordinates sharing a Gram
    matrix. See https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.orthogonal_mp_gram.html .
    """
    raw = terms(x)
    mean = w @ raw
    scale = np.sqrt(w @ ((raw - mean) ** 2))
    constant = np.ptp(raw, axis=0) == 0
    scale[constant] = 1
    normalized = (raw - mean) / scale
    normalized[:, constant] = 0
    intercept = w @ y
    gram = normalized.T @ (w[:, None] * normalized)
    cross = normalized.T @ (w[:, None] * (y - intercept))
    first = np.abs(cross).argmax(axis=0)
    cols = np.arange(y.shape[1])
    a = cross[first, cols]
    residual = np.abs(cross - gram[:, first] * a)
    # Nearly collinear columns would produce arbitrary, cancelling coefficients.
    residual[np.abs(gram[:, first]) >= 1 - 1e-10] = 0
    second = residual.argmax(axis=0)
    rho = gram[first, second]
    b = np.divide(cross[second, cols] - rho * a, 1 - rho**2, out=np.zeros_like(a),
                  where=residual[second, cols] > 1e-12)
    # Store coefficients in physical units. Constants, leaves and operations each
    # cost one node. The largest two-product expression uses thirteen nodes.
    idx = np.stack((first, second))
    coef = np.zeros((3, 2, y.shape[1]))
    coef[1, 0] = a / scale[first]
    coef[2, 0] = (a - rho * b) / scale[first]
    coef[2, 1] = b / scale[second]
    bias = intercept - (coef * mean[idx]).sum(axis=1)
    node_cost = 4 + (idx >= x.shape[1]).astype(int) + (idx >= 2 * x.shape[1]).astype(int)
    nodes = np.vstack((np.ones(len(cols), dtype=int), 1 + np.cumsum(node_cost, axis=0)))
    model = {"terms": idx, "coef": coef, "bias": bias, "nodes": nodes, "selected": cols * 0}
    validation = terms(val_x)
    mse = np.array([val_w @ ((val_y - _evaluate_features(model, validation, size)) ** 2)
                    for size in range(3)])
    allowance = TOLERANCE * (w @ ((y - intercept) ** 2))
    model["selected"] = np.argmax(mse <= mse.min(axis=0) + allowance, axis=0)
    model["validation_mse"] = mse
    return model


def describe_term(index):
    """Render a term exactly as ordered by the physical dictionary."""
    n = len(OBS_NAMES)
    if index < n:
        return OBS_NAMES[index]
    if index < 2 * n:
        return f"abs({OBS_NAMES[index - n]})"
    i, j = np.triu_indices(n)
    return f"{OBS_NAMES[i[index - 2*n]]} * {OBS_NAMES[j[index - 2*n]]}"


def unit_records(model, stats, layer, active, linear):
    """Undo discovery scaling for display and replay, retaining all constant units."""
    units = [{"unit": j, "nodes": 1, "bias": float(m), "terms": [], "constant": True,
              "formula": str(float(m))} for j, m in enumerate(stats["mean"][layer])]
    for col, j in enumerate(active):
        mu, sd = stats["mean"][layer, j], stats["std"][layer, j]
        size = model["selected"][col]
        bias = float(mu + sd * model["bias"][size, col])
        parts, formula = [], f"{bias:.6g}"
        for k in range(size):
            term = int(model["terms"][k, col])
            coefficient = float(sd * model["coef"][size, k, col])
            formula += f" {coefficient:+.6g} * {describe_term(term)}"
            parts.append([term, coefficient])
        units[j] = {
            "unit": int(j), "constant": False, "bias": bias, "terms": parts, "formula": formula,
            "nodes": model["nodes"][size, col], "validation_mse": model["validation_mse"][:, col],
            "path_nodes": model["nodes"][:, col], "linear_bias": float(mu + sd * linear[0, col]),
            "linear_weights": sd * linear[1:, col],
        }
    return units


def predict(directory, layer, unit, x):
    """Reconstruct a selected native activation from numerical coefficients only."""
    record = read(directory / f"layer-{layer}.json")["units"][unit]
    y = np.full(len(x), record["bias"], dtype=float)
    if record["terms"]:
        features = terms(x)
        for index, coefficient in record["terms"]:
            y += coefficient * features[:, index]
    return y


def matched_relu(x, w, targets, bank):
    """Choose the closest attainable positive mass for each independent random axis.

    Thresholds use discovery observations only. Respect ties by moving all equal
    projections together and preserve each reset's total sampling weight.
    """
    gen = np.random.default_rng(seed("discovery", bank, 310))
    axes = gen.normal(size=(x.shape[1], len(targets)))
    axes /= np.linalg.norm(axes, axis=0)
    thresholds = []
    for z, target in zip((x @ axes).T, targets, strict=True):
        order = np.argsort(z, kind="stable")
        sorted_z = z[order]
        last = np.r_[np.flatnonzero(np.diff(sorted_z)), len(z) - 1]
        masses = np.r_[1.0, 1 - np.cumsum(w[order])[last]]
        candidates = np.r_[np.nextafter(sorted_z[0], -np.inf), sorted_z[last]]
        thresholds.append(candidates[np.argmin(abs(masses - target))])
    return {"axes": axes, "threshold": np.asarray(thresholds)}


def relu_values(x, state):
    """Evaluate the same fixed controls on fresh observations."""
    return np.maximum(x @ state["axes"] - state["threshold"], 0)


def tree_predictions(x, y, w, test, depth, jobs):
    """Keep the original H1 split criterion, weighted leaf size and random state."""
    def fit(column):
        tree = DecisionTreeRegressor(max_depth=depth, min_weight_fraction_leaf=0.01,
                                     random_state=20261229)
        return tree.fit(x, column, sample_weight=w).predict(test)

    return np.column_stack(Parallel(n_jobs=jobs, prefer="threads")(delayed(fit)(col) for col in y.T))


def linear_fit(x, y, w):
    """Multi-target least squares is a negative control for a native basis gain.

    Multiplying all outputs by the same orthogonal matrix commutes with the fit.
    https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
    """
    scale = np.sqrt(w[:, None])
    design = np.column_stack((np.ones(len(x)), x))
    return np.linalg.lstsq(scale * design, scale * y, rcond=None)[0]


def compare(directory, splits, stats, layer, bank, active, targets, jobs):
    """Write reusable per-start energies for a single frozen basis."""
    d, v, t = splits
    w, val_w = rules.weights(d["start"]), rules.weights(v["start"])
    x, validation, test = d["obs"], v["obs"], t["obs"]
    y, val_y, truth = targets
    model = symbolic(x, y, w, validation, val_y, val_w)
    linear = linear_fit(x, y, w)
    formula = evaluate(model, test)
    if bank == 0:
        units = unit_records(model, stats, layer, active, linear)
        errors = rules.weights(t["start"]) @ ((truth - formula) ** 2)
        for j, error in zip(active, errors, strict=True):
            units[j]["test_mse"] = float(error)
        save_json(directory / f"layer-{layer}.json", {"units": units})
    errors = {
        "symbolic": rules._energy(truth - formula, t["start"]),
        "linear": rules._energy(truth - linear[0] - test @ linear[1:], t["start"]),
        "discovery_mean": rules._energy(truth, t["start"]),
    }
    for arm, depth in DEPTHS.items():
        guess = tree_predictions(inputs(x, arm), y, w, inputs(test, arm), depth, jobs)
        errors[arm] = rules._energy(truth - guess, t["start"])
    save_npz(directory / f"basis-{layer}-{bank}.npz", **model, linear_weights=linear, **errors)


def random_control(directory, d, t, stats, jobs):
    """First-layer controls have their own target energy, unlike H1 rotations."""
    active = np.flatnonzero(stats["std"][0] > 0)
    targets = stats["positive"][0, active]
    weights = rules.weights(d["start"])
    bases, losses, gaps = [], [], []
    for bank in range(BANKS):
        path = directory / f"random-relu-{bank}.npz"
        if not path.exists():
            state = matched_relu(d["obs"], weights, targets, bank)
            raw = relu_values(d["obs"], state)
            normal = rules.statistics(raw, d["start"])
            keep = normal["std"] > 0
            if not keep.any():
                raise ValueError("No varying random ReLU axes")
            y = rules.standardized(raw, normal)[:, keep]
            truth = rules.standardized(relu_values(t["obs"], state), normal)[:, keep]
            pred = tree_predictions(d["obs"], y, weights, t["obs"], 3, jobs)
            save_npz(path, **state, **normal, active=active, target=targets,
                     loss=rules._energy(truth - pred, t["start"]), base=rules._energy(truth, t["start"]))
        with np.load(path) as data:
            bases.append(data["base"])
            losses.append(data["loss"])
            gaps.append(np.abs(data["positive"] - targets))
    return np.stack(bases), np.stack(losses), np.stack(gaps)


def compare_random(base, loss, random_base, random_loss, gaps):
    """Bootstrap shared starts and independent banks with each bank's denominator."""
    n, k = len(base), len(random_base)
    gen = np.random.default_rng(seed("test", 0, 311))
    if base.sum() <= 0 or np.any(random_base.sum(1) <= 0):
        raise ValueError("Random feature comparison has a zero-energy arm")
    native = 1 - loss.sum() / base.sum()
    random = 1 - random_loss.sum(1) / random_base.sum(1)
    draws = []
    for _ in range(100):
        rows = gen.multinomial(n, np.full(n, 1 / n), size=100).T
        banks = gen.multinomial(k, np.full(k, 1 / k), size=100).T / k
        den, rand_den = base @ rows, random_base @ rows
        if np.any(den <= 0) or np.any(rand_den <= 0):
            raise ValueError("Undefined bootstrap denominator in random feature comparison")
        draws.extend(((random_loss @ rows) / rand_den * banks).sum(0) - (loss @ rows) / den)
    return {
        "native": native, "random": random.mean(), "delta": native - random.mean(),
        "ci": np.quantile(draws, [0.025, 0.975]), "bank_scores": random,
        "mean_abs_frequency_gap": gaps.mean(), "max_abs_frequency_gap": gaps.max(),
    }


@threadpool_limits.wrap(limits=1)
def run(root: Path, jobs: int = 4):
    """Run the predeclared alternative explanations after H1, keeping its results intact."""
    directory = root / "secondary"
    d, v, t = splits = [rules.sample(root, split) for split in ("discovery", "validation", "test")]
    pin(directory / "inputs.json", {
        "sha256": [digest(s["obs"], s["h"], s["start"]) for s in splits],
        "arms": DEPTHS, "banks": BANKS, "validation_tolerance": TOLERANCE,
        "symbolic_library": "intercept + up to two raw, absolute or quadratic terms",
    })
    stats = rules.statistics(d["h"], d["start"])
    standardized = [rules.standardized(data["h"], stats) for data in splits]
    base = []
    losses = {arm: [] for arm in (*DEPTHS, "symbolic", "linear", "discovery_mean")}
    for layer, std in enumerate(stats["std"]):
        active = np.flatnonzero(std > 0)
        if not len(active):
            raise ValueError(f"No varying coordinates in layer {layer}")
        z = [data[:, layer, active] for data in standardized]
        base.append(rules._energy(z[-1], t["start"]))
        layer_losses = {name: [] for name in losses}
        for bank in range(BANKS + 1):
            path = directory / f"basis-{layer}-{bank}.npz"
            if not path.exists():
                targets = z
                if bank:
                    q = rules.rotation(len(active), layer, bank - 1)
                    targets = [a @ q for a in z]
                compare(directory, splits, stats, layer, bank, active, targets, jobs)
            with np.load(path) as cached:
                for name in losses:
                    layer_losses[name].append(cached[name])
            log(f"Secondary H1 layer {layer}, basis {bank}/{BANKS}")
        for name in losses:
            losses[name].append(np.stack(layer_losses[name]))
    base = np.stack(base)
    losses = {key: np.stack(value) for key, value in losses.items()}
    random = random_control(directory, d, t, stats, jobs)
    save_npz(directory / "comparison.npz", base=base, **losses,
             random_base=random[0], random_loss=random[1], frequency_gaps=random[2])
    summary = {
        "rotations": BANKS, "primary_rotations": rules.ROTATIONS, "max_expression_nodes": 13,
        "validation_tolerance": TOLERANCE, "active_per_layer": (stats["std"] > 0).sum(axis=1),
        "comparisons": {arm: rules.intervals(base, loss) for arm, loss in losses.items()},
        "first_layer_random_relu": compare_random(base[0], losses["depth3"][0, 0], *random),
    }
    save_json(directory / "summary.json", summary)
    return summary
