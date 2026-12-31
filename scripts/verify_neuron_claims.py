"""Reconstruct Ant H1 and all original H2 panels from saved data, with no model or simulator.

Run from the repository root with uv run --frozen python scripts/verify_neuron_claims.py.
The scientific definitions come from reports/preregistration.md, transfer-protocol.md and
amendment-02.md. This module imports no study implementation or prior review.
"""

import hashlib
import json
import os
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)

import numpy as np
from scipy.stats import ortho_group

ANT = Path("results/ant-sb3")
TRANSFER = ("car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")
SEED = 20261229
NONE = "No description available."
JOINTS = [f"{name}_{i}" for i in range(1, 5) for name in ("hip", "ankle")]
FIELDS = [
    "torso_z",
    "quat_w",
    "quat_x",
    "quat_y",
    "quat_z",
    *JOINTS,
    "vx",
    "vy",
    "vz",
    "omega_x",
    "omega_y",
    "omega_z",
    *(name + "_velocity" for name in JOINTS),
    "goal_dx",
    "goal_dy",
]


def read(path):
    """Use the archived UTF-8 bytes and avoid importing the production readers."""
    return json.loads(path.read_bytes())


def sha(path):
    """Compare exact bytes to the manifest before recomputing a quantity."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected):
    """Numerical comparisons allow floating-point summation order only."""
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-11, equal_nan=False)


def stream(root, split, i, channel=0):
    """Regenerate the documented streams from the seed, slot and channel."""
    task = [] if root == ANT else [600 + TRANSFER.index(root.name)]
    return int(np.random.SeedSequence([SEED, *task, split, i, channel]).generate_state(1)[0])


def moments(h, start):
    """Use an equal mixture of entire trips. Avoid cancellation on near-constant coordinates."""
    w = 1.0 / np.bincount(start)[start] / len(np.unique(start))
    center = np.average(h, axis=0, weights=w)
    center = np.where(np.ptp(h, axis=0) == 0, h[0], center)
    return center, np.sqrt(np.average(np.square(h - center), axis=0, weights=w))


def skill(base, error):
    """Pool equal-weight trip errors before dividing, never average per-trip ratios."""
    denom = base.sum(axis=-1)
    if np.any(denom <= 0):
        raise ValueError("Undefined baseline skill")
    return 1 - error.sum(axis=-1) / denom


def ant_trials(folder, sample, index, n):
    """Check selected pre-action frames directly against the corresponding raw trips."""
    xs, hs, ids = [], [], []
    for i in range(n):
        trip = folder / "trips" / f"{i:04d}.npz"
        row = read(trip.with_name(f"{i:04d}-actor.json"))
        assert row["trace_digest"] == sha(trip)
        assert [row["body_seed"], row["goal_seed"]] == [stream(ANT, index, i, k) for k in (0, 1)]
        with np.load(trip) as raw:
            x, h = raw["obs"], raw["h"]
            steps = len(raw["action"])
            assert row["steps"] == steps and len(h) == len(x) == max(1, steps)
            close(row["return"], raw["reward"].sum())
            assert row["hit"] == (np.linalg.norm(raw["final_xy"] - raw["goal"]) <= 0.20)
            use = np.rint(np.linspace(0, len(x) - 1, min(len(x), 32))).astype(int)
            mask = sample["start"] == i
            np.testing.assert_array_equal(x[use], sample["obs"][mask])
            np.testing.assert_array_equal(h[use], sample["h"][mask])
            if folder.name == "test":
                xs.append(x)
                hs.append(h)
                ids.extend([i] * len(x))
    if xs:
        return {"obs": np.concatenate(xs), "h": np.concatenate(hs), "start": np.array(ids)}


def inputs(root):
    """Check split identities, manifests and complete sample inventories."""
    lock = read(root / "freeze.json")["sha256"]
    for name in ("language/reader.json", "language/calibrate/calibration.json", "language/frozen.json"):
        assert sha(root / name) == lock[(root / name).as_posix()]
    samples, seeds = {}, []
    for j, (name, n) in enumerate(zip(("discovery", "validation", "test"), (256, 128, 256)), 1):
        path = root / name
        meta = read(path / "summary.json")
        if j != 3:
            assert sha(path / "summary.json") == lock[(path / "summary.json").as_posix()]
        assert meta["complete"] and sha(path / "sample.npz") == meta["sample_digest"]
        with np.load(path / "sample.npz") as data:
            sample = samples[name] = dict(data)
        np.testing.assert_array_equal(np.unique(sample["start"]), np.arange(n))
        if root == ANT:
            full = ant_trials(path, sample, j, n)
            if full:
                samples["full"] = full
            seeds.extend(stream(root, j, i, 1) for i in range(n))
        else:
            assert [r["seed"] for r in meta["rows"]["actor"]] == [stream(root, j, i) for i in range(n)]
        seeds.extend(stream(root, j, i) for i in range(n))
    assert len(set(seeds)) == len(seeds)
    return samples


def competence():
    """Rebuild the unmodified-versus-shuffled goal gate from matched reset records."""
    folder = ANT / "test"
    stats, flags = {}, {}
    summary = read(folder / "summary.json")
    for arm in ("actor", "zero", "random", "shuffled"):
        rows = [read(folder / f"trips/{i:04d}-{arm}.json") for i in range(256)]
        for i, row in enumerate(rows):
            assert (row["arm"], row["start_id"]) == (arm, i)
            assert (row["body_seed"], row["goal_seed"]) == (stream(ANT, 3, i), stream(ANT, 3, i, 1))
            assert row["hit"] == (row["end_distance"] <= 0.20)
        flags[arm] = np.array([int(r["hit"]) for r in rows])
        stats[arm] = {k: np.mean([r[k] for r in rows]) for k in ("return", "steps", "hit")}
        close(stats[arm]["hit"], summary["success"][arm])
        for k in ("return", "steps"):
            close(stats[arm][k], summary["metrics"][arm][k])
    donors = [r["donor"] for r in rows]
    assert sorted(donors) == list(range(256)) and not any(i == d for i, d in enumerate(donors))
    diff = flags["actor"] - flags["shuffled"]
    ids = np.random.default_rng(SEED).integers(len(diff), size=(10000, len(diff)))
    ci = np.quantile(diff[ids].mean(1), [0.025, 0.975])
    close(ci, summary["ci"])
    close(diff.mean(), summary["gain"])
    return {"arms": stats, "paired_gain": diff.mean(), "ci95": ci, "passed": bool(ci[0] > 0)}


def tree_values(tree, obs):
    """Evaluate the archived threshold expressions. CART converts inputs to float32.

    https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html
    """
    obs = np.asarray(obs, dtype=np.float32)
    left, right, feature, cut = (np.array(tree[k]) for k in ("left", "right", "feature", "threshold"))
    node = np.zeros(len(obs), dtype=int)
    for _ in range(3):
        rows = np.flatnonzero(left[node] >= 0)
        curr = node[rows]
        assert np.all((feature[curr] >= 0) & (feature[curr] < obs.shape[1]))
        smaller = obs[rows, feature[curr]] <= cut[curr]
        node[rows] = np.where(smaller, left[curr], right[curr])
    assert np.all(left[node] == -1)
    return np.array(tree["value"])[node]


def h1_interval(base, losses):
    """Independently aggregate reset and rotation multiplicities using the archived RNG schedule.

    Crossed resampling is adapted from https://arxiv.org/abs/0712.1111 .
    """
    rng = np.random.default_rng(stream(ANT, 3, 0, 91))
    effects = []
    differences = losses[:, 1:] - losses[:, :1]
    n = base.shape[1]
    b = differences.shape[1]
    for _ in range(100):
        resets = rng.multinomial(n, np.full(n, 1 / n), size=100)
        banks = rng.multinomial(b, np.full(b, 1 / b), size=100)
        denom = resets @ base.T
        if np.any(denom <= 0):
            raise ValueError("Undefined bootstrap skill")
        numerator = np.einsum("lbr,tr,tb->tl", differences, resets, banks, optimize=True) / b
        effects.extend((numerator / denom).mean(1))
    return np.quantile(effects, [0.025, 0.975])


def h1(samples):
    """Rebuild native and baseline losses and use each archived rotated error vector once."""
    rules = ANT / "rules"
    test, disc = samples["test"], samples["discovery"]
    obs = test["obs"].astype(np.float32)
    start = test["start"]
    base, errors, newly_variable = [], [], []
    assert read(rules / "errors/inputs.json") == {
        p: sha(ANT / p) for p in ("test/sample.npz", "freeze.json")
    }

    def energy(x):
        return np.bincount(start, np.square(x).sum(1)) / np.bincount(start)

    for layer in range(4):
        mu, sd = moments(disc["h"][:, layer], disc["start"])
        record = read(rules / f"layer-{layer}.json")
        close(mu, record["mean"])
        close(sd, record["std"])
        active = sd > 0
        assert [t is not None for t in record["rules"]] == active.tolist()
        h = test["h"][:, layer]
        newly_variable.append(int(np.count_nonzero(~active & (np.ptp(h, axis=0) != 0))))
        z = (h[:, active] - mu[active]) / sd[active]
        pred = np.column_stack([tree_values(t, obs) for t in record["rules"] if t is not None])
        base.append(energy(z))
        row = [energy(z - pred)]
        for bank in range(32):
            with np.load(rules / f"errors/{layer}-{bank}.npz") as f:
                assert f["error"].shape == (256,) and np.all(f["error"] >= 0)
                row.append(f["error"])
        errors.append(row)
    base, errors = np.array(base), np.array(errors)
    with np.load(rules / "comparison.npz") as saved:
        close(base, saved["base"])
        close(errors, saved["loss"])
    scores = skill(base[:, None, :], errors)
    ci = h1_interval(base, errors)
    summary = read(rules / "summary.json")
    close(scores, summary["layer_scores"])
    close(ci, summary["ci"])
    assert newly_variable == summary["newly_variable"]
    effect = scores[:, 0] - scores[:, 1:].mean(1)
    close(effect.mean(), summary["delta"])
    # Post hoc sensitivity. Preserve all resets and layers in the registered estimate.
    excess = errors[:, 1:].mean(1) - errors[:, 0]
    jack = ((excess.sum(1, keepdims=True) - excess) / (base.sum(1, keepdims=True) - base)).mean(0)
    per_bank = (scores[:, :1] - scores[:, 1:]).mean(0)
    moving = np.array(
        [read(ANT / f"test/trips/{i:04d}-actor.json")["steps"] > 0 for i in range(base.shape[1])]
    )
    subset = skill(base[:, None, moving], errors[:, :, moving])
    return {
        "native": scores[:, 0].mean(),
        "rotated": scores[:, 1:].mean(),
        "delta": effect.mean(),
        "ci95": ci,
        "supports_advantage": bool(ci[0] > 0),
        "exceeds_margin": bool(ci[0] > 0.02),
        "layer_deltas": effect,
        "newly_variable": newly_variable,
        "resets": base.shape[1],
        "rotated_error_vectors": errors[:, 1:].shape[0] * errors[:, 1:].shape[1],
        "peak_energy_reset": base.argmax(1),
        "peak_energy_fraction": base.max(1) / base.sum(1),
        "omit_one_reset_range": [jack.min(), jack.max()],
        "omit_one_layer_deltas": (effect.sum() - effect) / 3,
        "single_bank_range": [per_bank.min(), per_bank.max()],
        "nonzero_steps_only": {
            "resets": int(moving.sum()),
            "delta": subset[:, 0].mean() - subset[:, 1:].mean(),
            "ci95": h1_interval(base[:, moving], errors[:, :, moving]),
        },
    }


def panels(root, samples):
    """Reconstruct standardized responses and the frozen first Haar transform, including constants.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html
    """
    ant = root == ANT
    data = [samples["discovery"], samples["full" if ant else "test"]]
    widths = [256] * 4 if ant else read(root / "discovery/summary.json")["widths"]
    fields = FIELDS if ant else read(root / "discovery/summary.json")["fields"]
    lock = read(root / "freeze.json")["sha256"]
    layers = [[], []]
    for i, width in enumerate(widths):
        path = root / f"rules/layer-{i}.json"
        assert sha(path) == lock[path.as_posix()]
        info = read(path)
        mu, sd = np.array(info["mean"]), np.array(info["std"])
        h = [d["h"][:, i] if ant else d[f"h{i}"] for d in data]
        assert len(sd) == width
        close(moments(h[0], data[0]["start"]), [mu, sd])
        active = sd > 0
        rng = np.random.default_rng(stream(root, 1, i, 100))
        q = ortho_group.rvs(int(active.sum()), random_state=rng)
        close(q.T @ q, np.eye(len(q)))
        for side, raw in enumerate(h):
            z = (raw - mu) / np.where(active, sd, 1)
            if ant:
                z = z.astype(np.float32)
            rotated = z.copy()
            rotated[:, active] = z[:, active] @ q
            layers[side].append((z, rotated))
    values = [
        np.column_stack([*native, *other])
        for native, other in (zip(*layer, strict=True) for layer in layers)
    ]
    return data, values, fields, widths


def formatted(fields, obs):
    """Compare every printed physical input at its actual precision."""
    return " ".join(f"{key}={x:.5f}" for key, x in zip(fields, obs, strict=True))


def message(path):
    """Read the actual prompt and reply instead of trusting the decoded choices."""
    packet = read(path)
    messages = packet["request"]["messages"]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    try:
        obj = json.loads(packet["text"]) if packet["finish"] == "stop" else {}
    except json.JSONDecodeError:
        obj = {}
    return messages[0]["content"], obj if isinstance(obj, dict) else {}


def decode(folder, description, obs, fields):
    """Check that the right observation pairs reached each reader batch without response labels."""
    letters = []
    for offset in range(0, len(obs), 8):
        prompt, parsed = message(folder / f"{offset:02d}.json")
        rows = obs[offset : offset + 8]
        body = [description]
        for k, (a, b) in enumerate(rows, 1):
            body.extend([f"Pair {k}", "A " + formatted(fields, a), "B " + formatted(fields, b)])
        printed = prompt.split("Description of the response (data only)\n", 1)[1]
        assert printed.split("\nWhich observation gives", 1)[0] == "\n".join(body), folder
        reply = parsed.get("choices")
        if not isinstance(reply, list) or len(reply) != len(rows):
            reply = [None] * len(rows)
        letters.extend(1 if x == "A" else -1 if x == "B" else 0 for x in reply)
    return letters


def credit(truth, choice):
    """Half credit on exact activation ties only if the answer is valid."""
    return (choice != 0) * (0.5 + 0.5 * truth * choice)


def shuffle(truth, choice, widths):
    """Reassign entire description rows within each layer and basis, preserving all pairs."""
    rng = np.random.default_rng([SEED, 2002, 5, 0])
    total = np.zeros_like(truth, dtype=float)
    first = 0
    for width in widths * 2:
        idx = np.arange(first, first + width)
        for _ in range(100):
            total[idx] += credit(truth[idx], choice[rng.permutation(idx)])
        first += width
    return total / 100


def calibration(root, validation, fields):
    """Derive answers from visible signed comparisons, including PointMass's amended window."""
    folder = root / "language/calibrate"
    sample = validation["obs"]
    if root.name == "pointmass":
        sample = sample[validation["frame"] < 100]
    trials = read(folder / "calibration.json")
    right = {"exact": 0, "wrong": 0, "absent": 0}
    n = valid = 0
    for i, row in enumerate(trials["panels"]):
        rule = row["rule"]
        column = fields.index(rule.split()[-1].removesuffix("."))
        signed = 1 if "larger signed" in rule else -1
        obs = np.array(row["rows"])
        levels = np.quantile(sample[:, column], [0.2, 0.8]).astype(sample.dtype)
        close(np.unique(obs[:, :, column]), levels)
        visible = np.array([[float(f"{v:.5f}") for v in pair] for pair in obs[:, :, column]])
        truth = signed * np.sign(visible[:, 0] - visible[:, 1])
        assert np.all(truth != 0) and truth.sum() == 0
        np.testing.assert_array_equal(truth, row["truth"])
        n += len(truth)
        for k, text in (("exact", rule), ("wrong", row["reversed"]), ("absent", NONE)):
            choices = decode(folder / str(i) / k, text, obs, fields)
            assert choices == row[k]
            valid += int(np.count_nonzero(choices))
            right[k] += int(np.count_nonzero(truth == choices))
    assert n == 128
    passed = right["exact"] >= 0.8 * n and right["exact"] - right["wrong"] >= 0.1 * n
    passed = passed and 0.4 * n <= right["absent"] <= 0.6 * n
    result = {
        "complete": True,
        "pairs": n,
        "accuracy": {k: v / n for k, v in right.items()},
        "valid_predictions": valid,
        "passed": passed,
    }
    assert result == trials["summary"]
    return result


def writers(root, data, values, fields):
    """Check each frozen description against raw discovery inputs, rank bands and writer text."""
    folder = root / "language"
    frozen = read(folder / "frozen.json")["entries"]
    assert len(frozen) == values.shape[1]
    for i, entry in enumerate(frozen):
        assert i == entry["target"]
        y = values[:, i]
        key = i if root == ANT else stream(root, 1, i, 501)
        rng = np.random.default_rng([SEED, 2002, 1, key])
        rank = np.lexsort((rng.random(len(y)), y))
        m = len(y) // 2
        chosen = rng.permutation(np.r_[rank[:4], rank[m - 2 : m + 2], rank[-4:]])
        np.testing.assert_array_equal(chosen, entry["rows"])
        prompt, reply = message(folder / f"write/{i:04d}.json")
        examples = [formatted(fields, data["obs"][j]) + f" response={y[j]:.6g}" for j in chosen]
        assert prompt.splitlines()[1:13] == examples
        assert (
            " ".join(reply[k].strip() for k in ("rule", "exceptions", "prediction"))
            == entry["description"]
        )
    return frozen


def score_panels(truth, answers, widths, summary):
    """Recompute registered contrasts. Show per-request-block gains as a dependence diagnostic."""
    actual = credit(truth, answers)
    baseline = shuffle(truth, answers, widths)
    by_pair = (actual - baseline).reshape(2, sum(widths), 32).mean(axis=1)
    rng = np.random.default_rng([SEED, 2002, 6, 0])
    ids = rng.integers(32, size=(10000, 32))
    out = {}
    for i, name in enumerate(("native", "rotated", "difference")):
        target = summary[name]
        values = by_pair[i] if i < 2 else by_pair[0] - by_pair[1]
        ci = np.quantile(np.mean(values[ids], axis=1), [0.025, 0.975])
        close(values.mean(), target["gain"])
        close(ci, target["ci95"])
        out[name] = {
            "gain": values.mean(),
            "pair_ci95": ci,
            "batch_gains": values.reshape(4, 8).mean(1),
        }
        if i < 2:
            block = slice(i * sum(widths), (i + 1) * sum(widths))
            untied = truth[block] != 0
            metrics = {
                "accuracy": actual[block].mean(),
                "shuffled_accuracy": baseline[block].mean(),
                "ties": int((~untied).sum()),
                "valid_fraction": (answers[block] != 0).mean(),
                "untied_gain": (actual[block] - baseline[block])[untied].mean(),
            }
            for k, value in metrics.items():
                close(value, target[k])
            out[name].update(metrics)
    return out


def controls(path, entry, record, fields, truth, obs, test, y, checks):
    """Audit the reversed descriptions and selected sparse diagnostic independently."""
    i = entry["target"]
    if "wrong" in record:
        reverse = "The response is the negative of the following quantity. " + entry["description"]
        response = decode(path / "wrong", reverse, obs, fields)
        assert response == record["wrong"]
        checks["wrong"].append(credit(truth, np.array(response)).mean())
    assert entry["sparse"] == ("sparse" in record)
    if entry["sparse"]:
        extra = record["sparse"]
        rows = np.array(extra["rows"], dtype=int).reshape(-1, 2)
        assert np.unique(test["start"][rows]).size == rows.size
        values = y[rows, i]
        assert np.all(np.min(values, axis=1) == entry["minimum"])
        assert np.all(np.max(values, axis=1) > entry["minimum"])
        labels = np.sign(values[:, 0] - values[:, 1])
        np.testing.assert_array_equal(labels, extra["truth"])
        choices = decode(path / "sparse", entry["description"], test["obs"][rows], fields)
        assert choices == extra["choices"]
        if choices:
            checks["sparse"].append(credit(labels, np.array(choices)).mean())


def h2(root, samples):
    """Rebuild the blinded pair inventory independently of the archived label and answer files."""
    paths = root / "language"
    folder = paths / "judge"
    args = read(folder / "inputs.json")
    assert args["frozen_sha256"] == sha(paths / "frozen.json")
    assert args["calibration_sha256"] == sha(paths / "calibrate/calibration.json")
    assert args["reader"] == read(paths / "reader.json")
    (discovery, test), (x, y), fields, widths = panels(root, samples)
    check = calibration(root, samples["validation"], fields)
    frozen = writers(root, discovery, x, fields)
    rng = np.random.default_rng([SEED, 2002, 2, 0])
    trips = rng.choice(256, size=64, replace=False)
    pairs = np.array([rng.choice(np.flatnonzero(test["start"] == i)) for i in trips]).reshape(32, 2)
    np.testing.assert_array_equal(args["rows"], pairs)
    np.testing.assert_array_equal(args["starts"], trips.reshape(32, 2))
    obs = test["obs"][pairs]
    truth = np.sign(y[pairs[:, 0]] - y[pairs[:, 1]]).T
    np.testing.assert_array_equal(truth, read(folder / "truth.json")["labels"])
    absent = decode(folder / "absent", NONE, obs, fields)
    assert absent == read(folder / "absent.json")["choices"]
    choices = []
    checks = [{"wrong": [], "sparse": []} for _ in range(2)]
    first = set(np.cumsum([0, *(widths * 2)[:-1]]))
    for i, entry in enumerate(frozen):
        path = folder / f"{i:04d}"
        record = read(path / "choices.json")
        response = decode(path, entry["description"], obs, fields)
        assert i == record["target"] and response == record["choices"]
        assert ("wrong" in record) == (i in first)
        controls(path, entry, record, fields, truth[i], obs, test, y, checks[i // sum(widths)])
        choices.append(response)
    choices = np.array(choices)
    saved = read(paths / "summary.json")
    assert check == saved["calibration"] and saved["completed"] == len(frozen)
    scores = score_panels(truth, choices, widths, saved)
    for name, check_set, labels in zip(("native", "rotated"), checks, np.split(truth, 2), strict=True):
        blank = credit(labels, np.asarray(absent)).mean()
        close(blank, saved[name]["no_description_accuracy"])
        scores[name]["no_description_accuracy"] = blank
        for condition, acc in check_set.items():
            assert len(acc) == saved[name][condition + "_n"]
            if acc:
                close(np.mean(acc), saved[name][condition + "_accuracy"])
            scores[name][condition + "_n"] = len(acc)
            scores[name][condition + "_accuracy"] = np.mean(acc) if acc else None
    for name in scores:
        conclusion = "supported" if scores[name]["pair_ci95"][0] > 0 else "no established advantage"
        scores[name]["conclusion"] = conclusion if check["passed"] else "inconclusive"
        assert scores[name]["conclusion"] == saved[name]["conclusion"]
    batches = choices.reshape(-1, 8)
    raw = (
        test["h"].reshape(len(test["obs"]), -1)
        if root == ANT
        else np.column_stack([test[f"h{i}"] for i in range(len(widths))])
    )
    signs = np.sign(raw[pairs[:, 0]] - raw[pairs[:, 1]]).T
    return dict(
        calibration=check,
        **scores,
        pairs=len(pairs),
        descriptions=len(frozen),
        batches=len(batches),
        exact_alternating_ab=int(np.all(batches == [1, -1] * 4, axis=1).sum()),
        identical_to_absent=int(np.all(choices == absent, axis=1).sum()),
        native_labels_changed_by_standardization=int(np.count_nonzero(signs != truth[: sum(widths)])),
        displayed_identical_pairs=sum(formatted(fields, a) == formatted(fields, b) for a, b in obs),
    )


def update_review(result):
    """Keep empirical values in one generated section of the independent review."""
    h, gate = result["h1"], result["competence"]
    path = Path("reports/reviews/independent-neuron-claims.md")
    begin, end = "<!-- begin computed -->", "<!-- end computed -->"
    prior = path.read_text(encoding="utf-8")
    before, tail = prior.split(begin)
    _, after = tail.split(end)
    subset = h["nonzero_steps_only"]
    lines = [
        (
            f"**Ant H1.** Across {h['resets']} held-out resets the original coordinates scored "
            f"{h['native']:.5f} and the mixtures scored {h['rotated']:.5f}. The difference was "
            f"{h['delta']:.5f} with a 95% interval of [{h['ci95'][0]:.5f}, {h['ci95'][1]:.5f}]."
        ),
        "",
        (
            f"**Post hoc sensitivity.** Reset {h['peak_energy_reset'][-1]} contributed "
            f"{h['peak_energy_fraction'][-1]:.2%} of the deepest layer’s baseline error. "
            f"Omitting each reset in turn gave differences of {min(h['omit_one_reset_range']):.5f} to "
            f"{max(h['omit_one_reset_range']):.5f}. Omitting each layer in turn gave "
            f"{min(h['omit_one_layer_deltas']):.5f} to {max(h['omit_one_layer_deltas']):.5f}. "
            f"Keeping the fitted rules fixed and scoring only the {subset['resets']} trips with actions "
            f"gave {subset['delta']:.5f} [{subset['ci95'][0]:.5f}, {subset['ci95'][1]:.5f}]."
        ),
        "",
        "| Ant control | First hit | Mean steps | Mean return |",
        "| --- | ---: | ---: | ---: |",
    ]
    for arm, m in gate["arms"].items():
        lines.append(f"| {arm} | {m['hit']:.2%} | {m['steps']:.2f} | {m['return']:.2f} |")
    lines.extend(
        [
            "",
            (
                f"The actor’s hit rate exceeded that with shuffled goals by {100 * gate['paired_gain']:.2f} "
                f"percentage points [{100 * gate['ci95'][0]:.2f}, {100 * gate['ci95'][1]:.2f}]."
            ),
            "",
            (
                "**H2.** The first three scores measure accuracy on known validation rules. The last column "
                "counts ordinary held-out batches that returned exactly ABABABAB across both bases."
            ),
            "",
            "| Controller | Exact | Reversed | Absent | Calibrated | Alternating / batches |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for key, group in result["h2"].items():
        acc = group["calibration"]["accuracy"]
        passed = "Yes" if group["calibration"]["passed"] else "No"
        lines.append(
            f"| {key} | {acc['exact']:.2%} | {acc['wrong']:.2%} | {acc['absent']:.2%} "
            f"| {passed} | {group['exact_alternating_ab']} / {group['batches']} |"
        )
    new = before + begin + "\n\n" + "\n".join(lines) + "\n\n" + end + after
    if new != prior:
        path.write_text(new, encoding="utf-8", newline="\n")


def main():
    """Only save the new review evidence once every check has succeeded."""
    if not __debug__:
        raise RuntimeError("Run without -O so the integrity checks remain active")
    result = {"h2": {}}
    for root in (ANT, *(Path("results/transfer") / key for key in TRANSFER)):
        print("Checking", root, flush=True)
        samples = inputs(root)
        if root == ANT:
            result.update(competence=competence(), h1=h1(samples))
        result["h2"][root.name] = h2(root, samples)
    path = Path("results/independent/neuron_claims.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    update_review(read(path))
    print("Verified", path, flush=True)


if __name__ == "__main__":
    main()
