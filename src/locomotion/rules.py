"""H1: compare equal-budget coordinate-wise trees, with episode and rotation uncertainty.

See reports/preregistration.md. Never use a joint multi-output tree here:
the total squared-error split gain would be invariant under rotation.
"""

from functools import lru_cache

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import ortho_group
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .freeze import fingerprint
from .runtime import COUNT, log, read, save_json, save_npz, seed

ROTATIONS = 32


def weights(starts):
    """Make every trip count equally, including short trips."""
    _, inverse, counts = np.unique(starts, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse] / len(counts)


def statistics(h, starts):
    """Keep all units for the inventory. Only varying axes enter the rotation."""
    w = weights(starts)
    mean = np.average(h, weights=w, axis=0)
    low = h.min(0)
    high = h.max(0)
    mean = np.where(low == high, low, mean)
    std = np.sqrt(np.average((h - mean) ** 2, axis=0, weights=w))
    return dict(mean=mean, std=std, positive=np.average(h > 0, axis=0, weights=w), low=low, high=high)


def rotation(k, layer, index):
    """Independent Haar O(k) via scipy.stats.ortho_group, with 1D and empty support."""
    rng = np.random.default_rng(seed("discovery", layer, 100 + index))
    if k <= 1:
        return np.eye(k) * rng.choice([-1, 1])
    return ortho_group.rvs(k, random_state=rng)


def _tree(x, y, w, test):
    """Weighted minimum leaf mass stays fixed regardless of episode length."""
    model = DecisionTreeRegressor(max_depth=3, min_weight_fraction_leaf=0.01, random_state=20261229)
    model.fit(x, y, sample_weight=w)
    return model, model.predict(test)


def fit(x, z, test, starts, jobs=1):
    """One deterministic three-level CART per coordinate, with the same physical inputs."""
    w = weights(starts)
    result = Parallel(n_jobs=jobs, prefer="threads")(
        delayed(_tree)(x, z[:, i], w, test) for i in range(z.shape[1])
    )
    return [r[0] for r in result], np.column_stack([r[1] for r in result])


def _encode(tree):
    """Store the actual rule as numbers, independent of sklearn serialization."""
    t = tree.tree_
    return dict(
        feature=t.feature,
        threshold=t.threshold,
        left=t.children_left,
        right=t.children_right,
        value=t.value[:, 0, 0],
    )


@lru_cache(maxsize=8)
def _load(directory, layer):
    return read(directory / f"layer-{layer}.json")


def predict(models_dir, layer, unit, x):
    """Use float32 inputs just as CART does, then undo standardization."""
    layer_data = _load(models_dir, layer)
    data = layer_data["rules"][unit]
    result = np.full(len(x), layer_data["mean"][unit], dtype=float)
    if data is not None:
        for i, row in enumerate(x.astype(np.float32)):
            k = 0
            while data["left"][k] != -1:
                k = data["left" if row[data["feature"][k]] <= data["threshold"][k] else "right"][k]
            result[i] += data["value"][k] * layer_data["std"][unit]
    return result


def sample(root, split):
    """Require full splits. A smoke run never qualifies for a locked comparison."""
    summary = read(root / split / "summary.json")
    if not summary["complete"]:
        raise ValueError(f"{split} incomplete")
    if fingerprint(root / split / "sample.npz") != summary["sample_digest"]:
        raise ValueError("Sample digest mismatch")
    with np.load(root / split / "sample.npz") as f:
        data = dict(f)
    starts = data["start"]
    if not np.array_equal(np.unique(starts), np.arange(COUNT[split])) or np.any(np.diff(starts) < 0):
        raise ValueError("Misaligned start IDs")
    if data["obs"].shape != (len(starts), 29) or data["h"].shape != (len(starts), 4, 256):
        raise ValueError("Unexpected trajectory axes")
    return data


def standardized(h, stats):
    return (h - stats["mean"]) / np.where(stats["std"] > 0, stats["std"], 1)


@threadpool_limits.wrap(limits=1)
def train(root, jobs=4, actor=None):
    """Freeze the native rules before opening the locked data."""
    directory = root / "rules"
    data = sample(root, "discovery")
    stats = statistics(data["h"], data["start"])
    save_npz(directory / "stats.npz", **stats)
    z = standardized(data["h"], stats)
    _load.cache_clear()
    for layer in range(z.shape[1]):
        active = np.flatnonzero(stats["std"][layer] > 0)
        x = data["obs"]
        trees, y = fit(x, z[:, layer, active], x, data["start"], jobs)
        rules = [None] * z.shape[2]
        for j, t in zip(active, trees):
            rules[j] = _encode(t)
        save_json(
            directory / f"layer-{layer}.json",
            dict(rules=rules, mean=stats["mean"][layer], std=stats["std"][layer]),
        )
        for i in (0, len(active) - 1):
            j = active[i]
            np.testing.assert_allclose(
                predict(directory, layer, j, x),
                y[:, i] * stats["std"][layer, j] + stats["mean"][layer, j],
                atol=1e-10,
            )
        # A basis change must invert to numerical precision and leave the policy unchanged.
        q = rotation(len(active), layer, 0)
        a = z[:, layer, active]
        np.testing.assert_allclose((a @ q) @ q.T, a, atol=1e-10)
        if actor is not None:
            # Check the action after restoring the native scale, including inactive units.
            for obs in x[:32]:
                original, hidden, _ = actor.forward(obs)
                replaced = hidden[layer].copy()
                sd = stats["std"][layer, active]
                mean = stats["mean"][layer, active]
                scaled = (replaced[active] - mean) / sd
                replaced[active] = ((scaled @ q) @ q.T) * sd + mean
                check_action = actor.forward(obs, patch=(layer, lambda _, v=replaced: v))[0]
                np.testing.assert_allclose(check_action, original, atol=1e-6, rtol=0)
        _, check = fit(x, -a[:, ::-1], x, data["start"], jobs)
        np.testing.assert_allclose(check, -y[:, ::-1], atol=1e-9)
        log(f"Layer {layer}: {len(active)} variable coordinates, rule replay and inversion verified.")


def _energy(y, start):
    """Mean squared vector norm per trip (no per-frame independence assumption)."""
    return np.bincount(start, weights=np.square(y).sum(1)) / np.bincount(start)


def intervals(base, loss):
    """Crossed bootstrap over reset rows and independent rotation banks.

    loss dimensions are layer, basis (identity first), and reset. The same
    bootstrap resets are shared by all methods across all layers.
    """
    if np.any(base.sum(1) <= 0):
        raise ValueError("Undefined score for a zero-energy layer")
    scores = 1 - loss.sum(-1) / base.sum(-1)[:, None]
    native = scores[:, 0].mean()
    rotated = scores[:, 1:].mean(0)
    rng = np.random.default_rng(seed("test", 0, 91))
    n = base.shape[-1]
    k = len(rotated)
    draws = []
    for _ in range(100):
        resets = rng.multinomial(n, np.full(n, 1 / n), size=100).T
        banks = rng.multinomial(k, np.full(k, 1 / k), size=100).T / k
        denom = base @ resets
        if np.any(denom <= 0):
            raise ValueError("Zero bootstrap energy; report undefined interval")
        by_layer = (loss @ resets) / denom[:, None, :]
        draws.extend(((by_layer[:, 1:] * banks).sum(axis=1) - by_layer[:, 0]).mean(axis=0))
    return dict(
        native=native,
        rotated=rotated.mean(),
        delta=native - rotated.mean(),
        ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        layer_scores=scores.tolist(),
        rotation_sd=float(rotated.std()),
        rotations=k,
        starts=n,
    )


@threadpool_limits.wrap(limits=1)
def score(root, jobs=4):
    """Use frozen trees and the same fit procedure on independently drawn rotations."""
    path = root / "rules"
    stats = dict(np.load(path / "stats.npz"))
    d = sample(root, "discovery")
    t = sample(root, "test")
    binding = path / "errors" / "inputs.json"
    inputs = {name: fingerprint(root / name) for name in ("test/sample.npz", "freeze.json")}
    if binding.exists() and read(binding) != inputs:
        raise ValueError("Cached basis fits belong to different data")
    save_json(binding, inputs)
    bases = []
    for layer in range(stats["std"].shape[0]):
        active = np.flatnonzero(stats["std"][layer] > 0)
        train_z = standardized(d["h"], stats)[:, layer, active]
        target = standardized(t["h"], stats)[:, layer, active]
        pred = np.column_stack([predict(path, layer, int(j), t["obs"]) for j in active])
        pred = (pred - stats["mean"][layer, active]) / stats["std"][layer, active]
        losses = [_energy(target - pred, t["start"])]
        bases.append(_energy(target, t["start"]))
        for index in range(ROTATIONS):
            f = path / "errors" / f"{layer}-{index}.npz"
            if not f.exists():
                q = rotation(len(active), layer, index)
                _, estimate = fit(d["obs"], train_z @ q, t["obs"], d["start"], jobs)
                save_npz(f, error=_energy(target @ q - estimate, t["start"]))
            with np.load(f) as a:
                losses.append(a["error"])
            log(f"Layer {layer}, rotation {index + 1}/{ROTATIONS}")
        losses_array = np.stack(losses)
        # Keep the error vectors so the interval can be recomputed without inference.
        save_npz(path / f"losses-{layer}.npz", loss=losses_array)
    full = np.stack([np.load(path / f"losses-{j}.npz")["loss"] for j in range(len(bases))])
    save_npz(path / "comparison.npz", base=np.stack(bases), loss=full)
    summary = intervals(np.stack(bases), full)
    summary["active_per_layer"] = (stats["std"] > 0).sum(axis=1)
    summary["newly_variable"] = ((stats["std"] == 0) & (np.ptp(t["h"], axis=0) > 0)).sum(axis=1)
    save_json(path / "summary.json", summary)
    return summary


@threadpool_limits.wrap(limits=1)
def language_data(root, split):
    """All pre-action test frames for uniform pair sampling, fixed discovery sample otherwise."""
    path = root / "rules"
    stats = dict(np.load(path / "stats.npz"))
    if split == "test":
        if not read(root / split / "summary.json")["complete"]:
            raise ValueError("incomplete test split")
        # Map large test arrays on disk instead of retaining duplicated activation matrices.
        directory = root / "language" / "inputs"
        directory.mkdir(parents=True, exist_ok=True)
        trips = [root / split / "trips" / f"{i:04d}.npz" for i in range(COUNT[split])]
        lengths = [max(1, read(f.with_name(f.stem + "-actor.json"))["steps"]) for f in trips]
        n = sum(lengths)
        obs = np.empty((n, 29))
        start = np.repeat(np.arange(len(trips)), lengths)
        raw = np.memmap(directory / "frames.tmp", dtype=np.float32, mode="w+", shape=(n, 4, 256))
        pos = 0
        for f, length in zip(trips, lengths):
            with np.load(f) as v:
                raw[pos : pos + length] = v["h"]
                obs[pos : pos + length] = v["obs"]
            pos += length
    else:
        d = sample(root, split)
        obs, start, raw = d["obs"], d["start"], d["h"]
    values = np.empty((len(obs), 2, 4, 256), dtype=np.float32)
    for begin in range(0, len(obs), 2048):
        chunk = values[begin : begin + 2048]
        chunk[:, 0] = standardized(raw[begin : begin + 2048], stats)
        chunk[:, 1] = chunk[:, 0]
        for layer, std in enumerate(stats["std"]):
            active = np.flatnonzero(std > 0)
            q = rotation(len(active), layer, 0)
            chunk[:, 1, layer, active] = chunk[:, 0, layer, active] @ q
    return obs, values.reshape(len(obs), -1), start
