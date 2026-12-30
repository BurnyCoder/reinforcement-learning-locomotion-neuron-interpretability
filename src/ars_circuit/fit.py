"""Finite replacement search on archived discovery frames. See reports/ars-circuit-protocol.md."""

from itertools import combinations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from locomotion.runtime import log


def weights(start):
    """Give each trip equal weight regardless of the number of sampled decisions."""
    ids, index, counts = np.unique(start, return_inverse=True, return_counts=True)
    return 1.0 / (len(ids) * counts[index])


def least_squares(x, y, w):
    """Weighted NumPy lstsq with an intercept, using double precision throughout."""
    # https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html
    root = np.sqrt(w)
    matrix = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(matrix * root[:, None], root * y, rcond=None)[0]


def dictionary(x):
    """The order and costs here are part of the frozen search budget."""
    terms = [(["x", i], 1) for i in range(2)]
    terms.extend((["square", i], 3) for i in range(2))
    terms.append((["product", 0, 1], 3))
    for i in range(2):
        knots = np.quantile(x[:, i], np.arange(1, 10) / 10)
        terms.extend((["abs", i, float(t)], 4) for t in np.unique(np.r_[0.0, knots]))
    return terms


def value(t, x):
    """Use one grammar for array scoring and closed-loop decisions."""
    kind, i, *extra = t
    if kind == "x":
        return x[i]
    if kind == "square":
        return x[i] * x[i]
    if kind == "product":
        return x[i] * x[extra[0]]
    if kind == "abs":
        return abs(x[i] - extra[0])
    raise ValueError(f"Unknown symbolic term {t}")


def tree(x, y, w, *, depth=None, leaves=None):
    """Serialize only splits and leaf constants. Internal training means are unused."""
    # https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html
    clf = DecisionTreeRegressor(
        max_depth=depth, max_leaf_nodes=leaves, min_samples_leaf=16, random_state=20261229
    ).fit(x, y, sample_weight=w)
    t = clf.tree_

    def export(k):
        left, right = int(t.children_left[k]), int(t.children_right[k])
        if left == right:
            return float(t.value[k, 0, 0])
        return [int(t.feature[k]), float(t.threshold[k]), export(left), export(right)]

    splits = clf.get_n_leaves() - 1
    rule = {
        "family": "tree",
        "root": export(0),
        "limit": depth,
        "leaf_cap": leaves,
        "depth": clf.get_depth(),
        "splits": splits,
        "nodes": 4 * splits + 1,
        "scalars": 2 * splits + 1,
    }
    if not np.array_equal(predict(rule, x, "raw"), clf.predict(x)):
        raise ValueError("Serialized tree changed discovery predictions")
    return rule


def leaf(root, x):
    """scikit-learn traverses trees on float32 features with double thresholds."""
    while isinstance(root, list):
        i, t, left, right = root
        root = left if float(np.float32(x[i])) <= t else right
    return root


def evaluate(rule, x):
    """Compute one raw output in the simulator, without any extra actor inputs."""
    if rule["family"] == "tree":
        return leaf(rule["root"], x)
    b, *coeff = rule["coef"]
    for scale, term in zip(coeff, rule["terms"], strict=True):
        b += scale * value(term, x)
    return b


def predict(rule, x, domain):
    """Apply constraints after fitting, as specified for the three target domains."""
    x = np.asarray(x, float)
    if rule["family"] == "tree":
        z = np.fromiter((leaf(rule["root"], row) for row in x), float, len(x))
    else:
        z = np.full(len(x), rule["coef"][0], float)
        for t, c in zip(rule["terms"], rule["coef"][1:], strict=True):
            z += c * value(t, x.T)
    if domain == "hidden":
        return np.maximum(z, 0)
    if domain == "bounded":
        return np.clip(z, -1, 1)
    if domain != "raw":
        raise ValueError(domain)
    return z


def fit_target(x, y, w, v, target, z, domain):
    """Fit on discovery only. Use validation for the registered tolerance and tie breaks."""
    terms = dictionary(x)
    columns = np.column_stack([value(t, x.T) for t, _ in terms])

    def formula(indices, family):
        coef = least_squares(columns[:, indices], y, w)
        chosen = [terms[i][0] for i in indices]
        nodes = 1 + sum(terms[i][1] + 4 for i in indices)
        literals = sum(t[0] == "abs" for t in chosen)
        return {
            "family": family,
            "terms": chosen,
            "coef": coef.tolist(),
            "nodes": nodes,
            "scalars": len(coef) + literals,
        }

    rules = [formula([], "mean"), formula([0, 1], "affine")]
    rules.extend(tree(x, y, w, depth=k) for k in (1, 2, 3))
    for count in (1, 2):
        for ids in combinations(range(len(terms)), count):
            if 1 + sum(terms[i][1] + 4 for i in ids) <= 15:
                rules.append(formula(list(ids), "symbolic"))
    for rule in rules:
        rule["discovery"] = float(w @ np.square(predict(rule, x, domain) - y))
        rule["validation"] = float(z @ np.square(predict(rule, v, domain) - target))
    variance = float(w @ np.square(y - w @ y))
    threshold = min(r["validation"] for r in rules) + 0.01 * variance
    selected = min(
        (r["nodes"], r["validation"], i) for i, r in enumerate(rules) if r["validation"] <= threshold
    )[2]
    return {
        "domain": domain,
        "variance": variance,
        "threshold": threshold,
        "rules": rules,
        "selected": selected,
        "exact": {"discovery": 0.0, "validation": 0.0},
    }


def search(d, v):
    """Reserve hidden, unbounded and motor targets separately and keep the full search."""
    x, y = d["obs"].astype(float), v["obs"].astype(float)
    w, z = weights(d["start"]), weights(v["start"])

    def observed(sample):
        return np.column_stack((sample["h0"], sample["raw"], sample["action"])).astype(float).T

    records = []
    domains = ["hidden"] * d["h0"].shape[1] + ["raw", "bounded"]
    for i, (a, b, domain) in enumerate(zip(observed(d), observed(v), domains, strict=True)):
        record = fit_target(x, a, w, y, b, z, domain)
        records.append(record)
        selected = record["rules"][record["selected"]]
        log(f"{domain} {i} chose {selected['family']} of {len(record['rules'])} by validation")
    return records
