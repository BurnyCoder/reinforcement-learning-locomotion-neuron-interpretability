"""Recalculate the Ant sparse diagnostic and alternative rule comparisons from saved records."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import ortho_group
from threadpoolctl import threadpool_limits

ROOT = Path("results/ant-sb3")
equal = np.testing.assert_array_equal


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10, equal_nan=False)


def draw(split, layer, stream):
    """Reproduce the registered discovery and test stream namespaces."""
    return np.random.default_rng(
        np.random.SeedSequence([20261229, split, layer, stream]).generate_state(1)[0]
    )


def normalize(x, starts):
    """Every trip contributes equal mass to discovery moments."""
    weight = 1 / np.bincount(starts)[starts]
    mean = np.average(x, axis=0, weights=weight)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight))
    constant = x.min(0) == x.max(0)
    mean[constant], std[constant] = x[0, constant], 1
    return mean, std


def sparse(discovery, mu, sigma):
    """Reconstruct discovery eligibility and the active/quiet pairs from test archives."""
    frozen = read("language/frozen.json")["entries"]
    expected = read("language/summary.json")
    test, starts = [], []
    for i, p in enumerate(sorted((ROOT / "test/trips").glob("*.npz"))):
        equal(int(p.stem), i)
        with np.load(p) as data:
            test.append(data["h"])
            starts.extend([i] * len(test[-1]))
    d = ((discovery - mu) / sigma).astype("f4")
    t = ((np.concatenate(test) - mu) / sigma).astype("f4")
    for i in range(4):
        active = np.ptp(discovery[:, i], axis=0) > 0
        q = ortho_group.rvs(int(active.sum()), random_state=draw(1, i, 100))
        rotated = (d[:, i, active] @ q).astype("f4")
        # A continuous rotated coordinate need not have an atom at zero.
        eligible = (rotated > rotated.min(0)).mean(0)
        equal(np.count_nonzero((eligible > 0) & (eligible <= 0.1)), 0)
    equal(sum(e["sparse"] for e in frozen[1024:]), 0)
    equal(expected["rotated"]["sparse_n"], 0)
    scores, missing, totals, hits = [], [], [], []
    for i, values in enumerate(d.reshape(len(d), -1).T):
        low = values.min()
        equal(frozen[i]["sparse"], 0 < (values > low).mean() <= 0.1)
        if not frozen[i]["sparse"]:
            continue
        equal(frozen[i]["minimum"], low)
        y = t[:, i // 256, i % 256]
        generator = np.random.default_rng([20261229, 2002, 3, i])
        seen = set()
        groups = []
        for mask in (y > low, y == low):
            selection = []
            for row in generator.permutation(np.flatnonzero(mask)):
                if starts[row] not in seen:
                    selection.append(row)
                    seen.add(starts[row])
                if len(selection) == 8:
                    break
            groups.append(selection)
        pairs = np.array([generator.permutation(pair) for pair in zip(*groups)], dtype=int).reshape(
            -1, 2
        )
        record = read(f"language/judge/{i:04d}/choices.json")["sparse"]
        equal(pairs.tolist(), record["rows"])
        labels = np.sign(y[pairs[:, 0]] - y[pairs[:, 1]])
        equal(labels, record["truth"])
        equal(len(record["choices"]), len(labels))
        if len(labels):
            hits.append(int(np.count_nonzero(labels == record["choices"])))
            totals.append(len(labels))
            scores.append(hits[-1] / totals[-1])
        else:
            missing.append(i)
    close(np.mean(scores), expected["native"]["sparse_accuracy"])
    equal(len(scores), expected["native"]["sparse_n"])
    return {
        "eligible": len(scores) + len(missing),
        "scored": len(scores),
        "empty_ids": missing,
        "pairs": sum(totals),
        "correct": sum(hits),
        "per_target": np.mean(scores),
        "pooled": sum(hits) / sum(totals),
        "rotated_eligible": 0,
    }


def skill(base, loss, summary, stream):
    """Resample starts and contrast banks. Each bank keeps its own denominator."""
    scores = 1 - loss.sum(-1) / base.sum(-1)
    native, others = scores.mean(0)[0], scores.mean(0)[1:]
    close(native, summary["native"])
    close(others.mean(), summary["rotated" if stream == 91 else "random"])
    close(native - others.mean(), summary["delta"])
    n, k = loss.shape[-1], len(others)
    gen = draw(3, 0, stream)
    draws = []
    for _ in range(100):
        reset = gen.multinomial(n, np.full(n, 1 / n), size=100)
        bank = gen.multinomial(k, np.full(k, 1 / k), size=100) / k
        ratios = ((loss @ reset.T) / (base @ reset.T)).mean(0).T
        draws.extend((ratios[:, 1:] * bank).sum(1) - ratios[:, 0])
    ci = np.percentile(draws, [2.5, 97.5])
    close(ci, summary["ci"])
    return {
        "native": native,
        "control": others.mean(),
        "difference": native - others.mean(),
        "ci": ci.tolist(),
    }


def energy(y, starts):
    """Sum errors over dimensions and average over frames within a reset."""
    return np.bincount(starts, np.square(y).sum(1)) / np.bincount(starts)


def controls(d, mu, sigma):
    """Check primary overlap, native coefficient residuals and random feature scales."""
    summary = read("secondary/summary.json")
    with np.load(ROOT / "secondary/comparison.npz") as f:
        arrays = dict(f)
    with np.load(ROOT / "rules/comparison.npz") as f:
        close(arrays["depth3"], f["loss"][:, :5])
    with np.load(ROOT / "test/sample.npz") as f:
        x, start = f["obs"], f["start"]
        z = (f["h"] - mu) / sigma
    i, j = np.triu_indices(x.shape[1])
    terms = np.column_stack((x, abs(x), x[:, i] * x[:, j]))
    for layer in range(4):
        y = z[:, layer, np.ptp(d["h"][:, layer], axis=0) > 0]
        close(energy(y, start), arrays["base"][layer])
        with np.load(ROOT / f"secondary/basis-{layer}-0.npz") as f:
            coefficients = f["linear_weights"]
            err = y - np.column_stack((np.ones(len(x)), x)) @ coefficients
            close(energy(err, start), f["linear"])
            size, col = f["selected"], np.arange(y.shape[1])
            err = y - f["bias"][size, col]
            for k, ids in enumerate(f["terms"]):
                err -= terms[:, ids] * f["coef"][size, k, col]
            close(energy(err, start), f["symbolic"])
        for bank in range(5):
            with np.load(ROOT / f"secondary/basis-{layer}-{bank}.npz") as f:
                for key in summary["comparisons"]:
                    equal(arrays[key][layer, bank], f[key])
    report = {
        name: skill(arrays["base"][:, None], arrays[name], record, 91)
        for name, record in summary["comparisons"].items()
    }
    for bank in range(4):
        with np.load(ROOT / f"secondary/random-relu-{bank}.npz") as f:
            raw = np.maximum(0, d["obs"] @ f["axes"] - f["threshold"])
            center, scale = normalize(raw, d["start"])
            test = np.maximum(0, x @ f["axes"] - f["threshold"])
            close(energy((test - center) / scale, start), arrays["random_base"][bank])
            equal(f["loss"], arrays["random_loss"][bank])
            weight = 1 / np.bincount(d["start"])[d["start"]]
            gaps = np.average((raw > 0).astype(float) - (d["h"][:, 0] > 0), axis=0, weights=weight)
            close(abs(gaps), arrays["frequency_gaps"][bank])
    base = np.vstack([arrays["base"][0], arrays["random_base"]])
    loss = np.vstack([arrays["depth3"][0, 0], arrays["random_loss"]])
    report["random_relu"] = skill(base[None], loss[None], summary["first_layer_random_relu"], 311)
    return report


@threadpool_limits.wrap(limits=1)
def main():
    """Recompute scores without retraining predictors or calling a model."""
    with np.load(ROOT / "discovery/sample.npz") as f:
        d = dict(f)
    mu, sigma = normalize(d["h"], d["start"])
    result = {"sparse": sparse(d["h"], mu, sigma), "baselines": controls(d, mu, sigma)}
    path = Path("results/cpu-release/secondary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["sparse"])


if __name__ == "__main__":
    main()
