"""Reconstruct the archived prediction, language and swap tests without model calls.

Run from the root with uv run --frozen python -m scripts.recheck_readers.
The definitions come from reports/preregistration.md and reports/transfer-protocol.md.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.stats import ortho_group, rankdata
from threadpoolctl import threadpool_limits

BASE = Path("results")
TRANSFER = ("car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")
SEED = 20261229


def read(path):
    """Keep the archives read-only."""
    return json.loads(path.read_bytes())


def stream(key, layer, purpose):
    """Match the recorded discovery namespace for the first rotation and sign controls."""
    actor = [] if key == "ant-sb3" else [600 + TRANSFER.index(key)]
    return np.random.SeedSequence([SEED, *actor, 1, layer, purpose]).generate_state(1)[0]


def tree(model, obs):
    """Traverse stored thresholds, using float32 input as required by sklearn.tree."""
    if model is None:
        return np.zeros(len(obs))
    data = obs.astype(np.float32, copy=False)
    left, right, field, split = (np.array(model[k]) for k in ("left", "right", "feature", "threshold"))
    node = np.zeros(len(obs), int)
    for _ in range(3):
        i = np.flatnonzero(left[node] >= 0)
        j = node[i]
        node[i] = np.where(data[i, field[j]] <= split[j], left[j], right[j])
    np.testing.assert_array_equal(left[node], -1)
    return np.array(model["value"])[node]


def credit(key, choice):
    """Give half credit to tied responses, unless the prediction is invalid."""
    return (choice != 0) * (1.0 + choice * key) / 2


def overlap(obs, labels):
    """Post hoc diagnostic. Retain all pairs in the registered comparison."""
    printed = np.array([format(v, ".5f") for v in obs.flat]).reshape(obs.shape)
    result = {}
    for kind, a in (("text", printed), ("numeric", printed.astype(float))):
        same = np.all(a[:, 0] == a[:, 1], axis=1)
        result[f"identical_{kind}_pairs"] = int(same.sum())
        result[f"identical_{kind}_untied"] = int(np.count_nonzero(labels[:, same]))
        result[f"identical_{kind}_indices_zero_based"] = np.flatnonzero(same).tolist()
    return result


def distinct_numeric_scores(actual, shuffled, diagnostics):
    """Post hoc PointMass check. Mask entire pairs after computing the original shuffles."""
    keep = np.ones(actual.shape[1], dtype=bool)
    keep[diagnostics["identical_numeric_indices_zero_based"]] = False
    assert keep.any()
    result = {"pairs": int(keep.sum())}
    for name, ids in zip(("native", "rotated"), np.split(np.arange(len(actual)), 2), strict=True):
        fixed, null = actual[ids][:, keep], shuffled[ids][:, keep]
        result[name] = {
            "accuracy": float(fixed.mean()),
            "shuffled_accuracy": float(null.mean()),
            "gain": float((fixed - null).mean()),
        }
    return result


def decode(path, description="", obs=None):
    """Check the raw answer, including the presented observations for common pairs."""
    record = read(path)
    prompt = record["request"]["messages"][0]["content"]
    assert description in prompt, path
    panel = prompt.rsplit("\nPair 1\n", 1)[-1]
    assert "response=" not in panel, path
    fields = [line[2:].split() for line in panel.splitlines() if line.startswith(("A ", "B "))]
    if obs is not None:
        expected = [[f"{v:.5f}" for v in row] for row in obs.reshape(-1, obs.shape[-1])]
        assert [[word.split("=")[1] for word in line] for line in fields] == expected, path
    letters = json.loads(record["text"])["choices"]
    assert record["finish"] == "stop" and len(letters) * 2 == len(fields)
    return [{"A": 1, "B": -1}[x] for x in letters]


def calibration(root):
    """Recount balanced synthetic questions, including the single-pair Ant diagnostic."""
    folder = root / "language/calibrate"
    record = read(folder / "calibration.json")
    correct = {"exact": 0, "wrong": 0, "absent": 0}
    n = 0
    for i, panel in enumerate(record["panels"]):
        truth = np.array(panel["truth"])
        assert truth.sum() == 0
        n += len(truth)
        path = folder / str(i)
        first = read(path / "exact/00.json")["request"]["messages"][0]["content"]
        row = first.split("\nA ")[1].splitlines()[0]
        names = [entry.split("=")[0] for entry in row.split()]
        column = names.index(panel["rule"].split()[-1].rstrip("."))
        signed = np.round(np.array(panel["rows"])[:, :, column], 5)
        order = 1 if "larger" in panel["rule"] else -1
        np.testing.assert_array_equal(order * np.sign(signed[:, 0] - signed[:, 1]), truth)
        for kind in correct:
            answers = []
            for file in sorted((path / kind).glob("*.json")):
                answers += decode(file)
            np.testing.assert_array_equal(answers, panel[kind])
            correct[kind] += int(np.sum(truth == answers))
    assert n == 128
    passed = (
        correct["exact"] >= 0.8 * n
        and correct["exact"] - correct["wrong"] >= 0.1 * n
        and 0.4 * n <= correct["absent"] <= 0.6 * n
    )
    assert record["summary"]["passed"] == passed
    for key, count in correct.items():
        assert count / n == record["summary"]["accuracy"][key]
    return {"pairs": n, "correct": correct, "passed": passed}


def reader(root, obs, truth, widths, discovery, descriptions):
    """Check the writer inputs, blinded answer files, permutation null and pair bootstrap."""
    folder = root / "language"
    judge = folder / "judge"
    np.testing.assert_array_equal(truth, read(judge / "truth.json")["labels"])
    choices = np.zeros_like(truth)
    absent = np.array(read(judge / "absent.json")["choices"])
    words = []
    for i, entry in enumerate(descriptions):
        assert i == entry["target"]
        writer = read(folder / f"write/{i:04d}.json")
        raw = json.loads(writer["text"])
        description = " ".join(raw[k].strip() for k in ("rule", "exceptions", "prediction"))
        assert description and description == entry["description"]
        words.append(len(description.split()))
        rows = entry["rows"]
        assert len(set(rows)) == 12
        lines = writer["request"]["messages"][0]["content"].splitlines()[1:13]
        for line, row in zip(lines, discovery[rows], strict=True):
            assert [v.split("=")[1] for v in line.split()[:-1]] == [f"{v:.5f}" for v in row]
        path = judge / f"{i:04d}"
        for k in range(0, 32, 8):
            choices[i, k : k + 8] = decode(path / f"{k:02d}.json", description, obs[k : k + 8])
        np.testing.assert_array_equal(choices[i], read(path / "choices.json")["choices"])
    for k in range(0, 32, 8):
        np.testing.assert_array_equal(
            decode(judge / f"absent/{k:02d}.json", obs=obs[k : k + 8]), absent[k : k + 8]
        )
    actual = credit(truth, choices)
    shuffled = np.zeros_like(actual)
    gen = np.random.default_rng([SEED, 2002, 5, 0])
    offset = 0
    for width in widths * 2:
        group = slice(offset, offset + width)
        shuffled[group] = (
            sum(credit(truth[group], gen.permutation(choices[group])) for _ in range(100)) / 100
        )
        offset += width
    paired = (actual - shuffled).reshape(2, sum(widths), 32).mean(axis=1)
    idx = np.random.default_rng([SEED, 2002, 6, 0]).integers(32, size=(10000, 32))
    result = dict(
        overlap(obs, truth),
        calibration=calibration(root),
        targets=len(choices),
        pairs=len(obs),
        over_60_words=int(np.sum(np.array(words) > 60)),
    )
    if root.name == "pointmass":
        result["post_hoc_distinct_numeric"] = distinct_numeric_scores(actual, shuffled, result)
    saved = read(folder / "summary.json")
    for i, (name, gain) in enumerate(
        zip(("native", "rotated", "difference"), [*paired, paired[0] - paired[1]])
    ):
        ci = np.quantile(gain[idx].mean(axis=1), [0.025, 0.975])
        np.testing.assert_allclose(ci, saved[name]["ci95"], atol=1e-14)
        np.testing.assert_allclose(gain.mean(), saved[name]["gain"], atol=1e-14)
        result[name] = {"gain": float(gain.mean()), "ci95": ci.tolist()}
        if i < 2:
            ids = slice(i * sum(widths), (i + 1) * sum(widths))
            ties = truth[ids] == 0
            result[name].update(
                accuracy=float(actual[ids].mean()),
                ties=int(ties.sum()),
                shuffled_accuracy=float(shuffled[ids].mean()),
                untied_accuracy=float(actual[ids][~ties].mean()),
                same_as_absent=int(np.all(choices[ids] == absent, axis=1).sum()),
            )
            for field in ("accuracy", "ties", "shuffled_accuracy", "untied_accuracy"):
                np.testing.assert_allclose(result[name][field], saved[name][field])
    return result


def project(values, ends):
    """Directed change from each original toward the other goal or command."""
    axis = np.subtract(ends[::-1], ends, dtype=float)
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    delta = np.subtract(values, values[:, :1], dtype=float)
    return np.einsum("ijk,ik->ij", delta, axis / np.where(length == 0, 1, length))


def trials(folder, ant, budget):
    """Rebuild the signed swap endpoint for every recorded start in both directions."""
    shifts, doses, obs, hidden = [], [], [], []
    files = sorted(folder.glob("start_*.npz"))
    assert len(files) == budget
    labels = None
    for i, file in enumerate(files):
        with np.load(file) as s:
            assert s["index"] == i
            if not ant and not s["matched"]:
                continue
            current = (s["arm"], s["layer"], s["unit"])
            if labels is None:
                labels = current
            for a, b in zip(labels, current):
                np.testing.assert_array_equal(a, b)
            assert labels[0][0] == "original"
            action = s["action"]
            ends = s["goals"] if ant else action[:, 0]
            vector = project(s["xy"][:, :, -1] if ant else action, ends)
            np.testing.assert_allclose(vector, s["d5" if ant else "projection"], atol=1e-12)
            for arm, expected in (("sham", action[:, 0]), ("whole", action[::-1, 0])):
                np.testing.assert_allclose(
                    action[:, labels[0] == arm] - expected[:, None], 0, atol=1e-6
                )
            shifts.append(vector.mean(axis=0))
            doses.append(s["dose" if ant else "requested"][0])
            obs.append(s["obs"])
            hidden.append(s["hidden"].reshape(2, -1))
    return labels, np.stack(shifts), np.median(doses, axis=0), np.stack(obs), np.stack(hidden)


def swaps(root, layers):
    """Check selection, peers, sign controls and the paired bootstrap for the selected units."""
    ant = root.name == "ant-sb3"
    folder = root / ("steering" if ant else "edits")
    (arm, level, _), screen, dose, _, _ = trials(folder / "discovery", ant, 32)
    (kind, layer, unit), effects, _, x, h = trials(folder / "test", ant, 128)
    frozen = read(folder / "discovery/summary.json")["candidates"]
    saved = read(folder / "test/summary.json")
    n = len(effects)
    if ant:
        freq = np.load(root / "rules/stats.npz")["positive"]
        gen = np.random.default_rng([SEED, 303])
        indices = np.random.default_rng([SEED, 304]).integers(n, size=(10000, n))
    else:
        assert saved["matched"] == n
        draws = np.random.default_rng([SEED, 703]).multinomial(n, [1 / n] * n, size=10000) / n
    result = []
    begin = 0
    for i, model in enumerate(layers):
        valid = (arm == "swap") & (level == i)
        mean = screen[:, valid].mean(axis=0)
        j = int(np.argmax(mean))
        assert mean[j] > 0 and j == frozen[i]["unit"] == saved["candidates"][i]["unit"]
        rates = freq[i] if ant else model["positive"]
        ranks = rankdata(np.column_stack([rates, dose[valid]]), axis=0)
        distance = np.sum((ranks - ranks[j]) ** 2, axis=1)
        distance[j] = np.inf
        peers = np.argsort(distance, kind="stable")[:8]
        np.testing.assert_array_equal(peers, frozen[i]["peers"])
        np.testing.assert_array_equal(peers, saved["candidates"][i]["peers"])
        if not ant:
            gen = np.random.default_rng(stream(root.name, i, 410))
        null = [gen.permutation(len(rates))[j] for _ in range(100)]
        if ant:
            np.testing.assert_array_equal(null, frozen[i]["null_units"])
        actual = np.sign(h[:, 1, begin + j] - h[:, 0, begin + j])
        predictions = np.column_stack([tree(t, x.reshape(n * 2, -1)) for t in model["rules"]])
        prediction = (predictions * model["std"] + model["mean"]).reshape(n, 2, -1)
        signs = np.sign(prediction[:, 1] - prediction[:, 0])
        gain = actual * (signs[:, j] - signs[:, null].mean(axis=1)) / 2
        swap = (kind == "swap") & (layer == i)
        own = effects[:, swap & (unit == j)].ravel()
        random = (kind == "random") & (layer == i) & (unit == j)
        assert random.sum() == 8
        panel = np.column_stack(
            [
                gain,
                own,
                own - effects[:, swap & np.isin(unit, peers)].mean(1),
                own - effects[:, random].mean(1),
            ]
        )
        sample = panel[indices].mean(axis=1) if ant else draws @ panel
        ci = np.quantile(sample, [0.025, 0.975], axis=0)
        names = ["prediction", "d5"] if ant else ["sign_gain", "swap_projection"]
        record = saved["candidates"][i]["contrasts" if ant else "effects"]
        contrasts = {}
        for col, key in enumerate([*names, "over_peers", "over_random"]):
            estimate = float(panel[:, col].mean())
            np.testing.assert_allclose(estimate, record[key]["mean"], atol=1e-12)
            np.testing.assert_allclose(ci[:, col], record[key]["ci95" if ant else "ci"], atol=1e-12)
            contrasts[key] = {"mean": estimate, "ci95": ci[:, col].tolist()}
            if ant:
                lower = float(np.quantile(sample[:, col], 0.05 / 16))
                np.testing.assert_allclose(lower, record[key]["lower"], atol=1e-12)
                contrasts[key]["lower"] = lower
        result.append({"layer": i, "unit": j, "tests": contrasts})
        begin += len(rates)
    return {"planned": 128, "matched": n, "candidates": result}


def verify_inputs(root):
    """Verify frozen data files and actual reset membership rather than filenames alone."""
    for name, digest in read(root / "freeze.json")["sha256"].items():
        if name.startswith("results/"):
            raw = Path(name).read_bytes()
            if name.endswith(".json") and hashlib.sha256(raw).hexdigest() != digest:
                # Git may expand line endings on Windows. Do not normalize binary inputs.
                raw = raw.replace(b"\r\n", b"\n")
            assert hashlib.sha256(raw).hexdigest() == digest, name
    seen = set()
    for split, expected in (("pilot", 32), ("discovery", 256), ("validation", 128), ("test", 256)):
        summary = read(root / split / "summary.json")
        if "rows" in summary:
            ids = {x["seed"] for x in summary["rows"]["actor"]}
        else:
            ids = {read(f)["body_seed"] for f in (root / split / "trips").glob("*-actor.json")}
        assert len(ids) == expected and seen.isdisjoint(ids)
        seen.update(ids)
        if split != "pilot":
            digest = hashlib.sha256((root / split / "sample.npz").read_bytes()).hexdigest()
            assert digest == summary["sample_digest"]
    return len(seen)


def inputs(root, test):
    """Derive the common-pair labels from archived responses, including basis changes."""
    ant = root.name == "ant-sb3"
    if ant:
        # Ant samples from all states, whereas transfer draws from at most 32 per trip.
        with_trips = sorted((root / "test/trips").glob("*.npz"))
        start, data = [], []
        for i, file in enumerate(with_trips):
            with np.load(file) as trip:
                data.append((trip["obs"], trip["h"]))
                start.extend([i] * len(data[-1][0]))
        obs, activations = (np.concatenate(part) for part in zip(*data))
        start = np.array(start)
    else:
        start, obs = test["start"], test["obs"]
    gen = np.random.default_rng([SEED, 2002, 2, 0])
    ids = gen.choice(256, size=64, replace=False)
    rows = np.array([gen.choice(np.flatnonzero(start == i)) for i in ids]).reshape(32, 2)
    inputs = read(root / "language/judge/inputs.json")
    np.testing.assert_array_equal(rows, inputs["rows"])
    np.testing.assert_array_equal(ids.reshape(32, 2), inputs["starts"])
    layers = [read(f) for f in sorted((root / "rules").glob("layer-*.json"))]
    native, rotated = [], []
    for i, spec in enumerate(layers):
        scale = np.array(spec["std"])
        valid = scale > 0
        h = activations[:, i] if ant else test[f"h{i}"]
        z = (h[rows] - spec["mean"]) / np.where(valid, scale, 1)
        if ant:
            z = z.astype(np.float32)
        q = ortho_group.rvs(
            int(valid.sum()), random_state=np.random.default_rng(stream(root.name, i, 100))
        )
        transformed = z.copy()
        transformed[:, :, valid] = z[:, :, valid] @ q
        native.append(z)
        rotated.append(transformed)
    values = np.concatenate(native + rotated, axis=-1)
    truth = np.sign(values[:, 0] - values[:, 1]).T.astype(int)
    return obs[rows], truth, layers


def numerical(root, discovery, test, layers):
    """Compute standardized native losses anew. Use archived rotation loss vectors."""
    ant = root.name == "ant-sb3"
    folder = root / ("rules" if ant else "score")
    with np.load(folder / "comparison.npz") as matrix:
        base, losses = matrix["base"], matrix["loss" if ant else "depth3"]
    start = test["start"]
    assert losses.shape == (len(layers), 33, 256)
    w = 1 / np.bincount(discovery["start"])[discovery["start"]]

    def energy(x):
        return np.bincount(start, weights=np.sum(x * x, axis=1)) / np.bincount(start)

    for i, model in enumerate(layers):
        train, held = (d["h"][:, i] if ant else d[f"h{i}"] for d in (discovery, test))
        mean = np.average(train, weights=w, axis=0)
        std = np.sqrt(np.average((train - mean) ** 2, weights=w, axis=0))
        active = np.ptp(train, axis=0) > 0
        np.testing.assert_allclose(mean, model["mean"], atol=1e-10)
        np.testing.assert_allclose(std, model["std"], atol=1e-10)
        pred = np.column_stack([tree(t, test["obs"]) for t in model["rules"] if t])
        target = (held - mean)[:, active] / std[active]
        np.testing.assert_allclose(energy(target), base[i], atol=1e-9)
        np.testing.assert_allclose(energy(target - pred), losses[i, 0], atol=1e-9)
        for j in range(32):
            file = folder / (f"errors/{i}-{j}.npz" if ant else f"basis-{i}-{j + 1}.npz")
            with np.load(file) as archive:
                np.testing.assert_array_equal(archive["error" if ant else "depth3"], losses[i, j + 1])
    gen = np.random.default_rng(np.random.SeedSequence([SEED, 3, 0, 91]).generate_state(1)[0])
    draws = []
    for _ in range(100):
        counts = gen.multinomial(256, [1 / 256] * 256, size=100)
        banks = gen.multinomial(32, [1 / 32] * 32, size=100) / 32
        gap = losses[:, 1:] - losses[:, :1]
        sample = np.einsum("lbr,tr,tb->tl", gap, counts, banks, optimize=True) / (counts @ base.T)
        draws.extend(sample.mean(axis=1))
    scores = 1 - losses.mean(axis=-1) / base.mean(axis=-1, keepdims=True)
    saved = read(folder / "summary.json")
    saved = saved.get("primary", saved)
    ci = np.quantile(draws, [0.025, 0.975])
    np.testing.assert_allclose(scores, saved["layer_scores"], atol=1e-12)
    np.testing.assert_allclose(ci, saved["ci"], atol=1e-12)
    delta = scores[:, 0].mean() - scores[:, 1:].mean()
    np.testing.assert_allclose(delta, saved["delta"], atol=1e-12)
    return {
        "native": float(scores[:, 0].mean()),
        "rotated": float(scores[:, 1:].mean()),
        "delta": float(delta),
        "ci95": ci.tolist(),
        "resets": len(np.unique(start)),
    }


@threadpool_limits.wrap(limits=1)
def inspect(root):
    """Rebuild each result independently of the publication code and tests."""
    print(datetime.now(UTC).isoformat(), root, flush=True)
    count = verify_inputs(root)
    with np.load(root / "discovery/sample.npz") as d, np.load(root / "test/sample.npz") as t:
        discovery, test = dict(d), dict(t)
    obs, truth, layers = inputs(root, test)
    widths = [len(layer["mean"]) for layer in layers]
    descriptions = read(root / "language/frozen.json")["entries"]
    result = {
        "distinct_reset_seeds": count,
        "widths": widths,
        "numerical": numerical(root, discovery, test, layers),
        "reader": reader(root, obs, truth, widths, discovery["obs"], descriptions),
        "swaps": swaps(root, layers),
    }
    return result


def report(output):
    """Keep the post hoc restriction and the full comparison visible side by side."""
    m = output["pointmass"]["reader"]
    subset = m["post_hoc_distinct_numeric"]
    lines = []
    for label, panel in (("Original", m), ("Post hoc", subset)):
        for basis in ("native", "rotated"):
            record = panel[basis]
            lines.append(
                f"| {label} | {basis} | {panel['pairs']} | {record['accuracy']:.3%} | "
                f"{record['shuffled_accuracy']:.3%} | {100 * record['gain']:+.3f} |"
            )
    targets = sum(x["reader"]["targets"] for x in output.values() if "reader" in x)
    return f"""# Independent reconstruction of the neuron tests

The [calculation record](../../results/cpu-release/readers.json) reproduces the primary Ant tree advantage, failed reader calibrations and short swap results. A separate check found that rounding hid physical differences in some PointMass questions. The original scores and all archived trials remain intact.

## What the PointMass reader could see

The [prompts](../../src/transfer/prompts.py) display each field to five decimal places. Across the [common test pairs](../../results/transfer/pointmass/language/judge/inputs.json), {m["identical_numeric_pairs"]} of {m["pairs"]} pairs had equal printed numbers when treating both signs of zero as the same value. In {m["identical_text_pairs"]} pairs, even the strings of field values were identical. See [an actual request](../../results/transfer/pointmass/language/judge/0000/00.json), the [unrounded sample](../../results/transfer/pointmass/test/sample.npz) and the [answer key](../../results/transfer/pointmass/language/judge/truth.json).

Those numerically equal pairs contained {m["identical_numeric_untied"]:,} comparisons with unequal hidden responses across both bases. The pairs with identical strings alone contained {m["identical_text_untied"]:,}. These are target-by-pair counts. A difference in hidden response does not imply a visible difference in the prompt.

| Panel | Basis | Pairs | Assigned | Shuffled | Gain in percentage points |
|---|---|---:|---:|---:|---:|
{chr(10).join(lines)}

The **post hoc** rows retain only pairs whose printed observations differ numerically. They reuse the original answers, within-layer permutations and tie credit, without asking the reader again. Removing pairs also changes which parts of the movement are represented. This comparison cannot isolate a causal effect of rounding. It has no new significance test. [Calibration failed](../../results/transfer/pointmass/language/calibrate/calibration.json) even with the [early validation window](../amendment-02.md), so neither panel establishes that the descriptions are useful.

## Evidence and limits

Run `uv run --frozen python -m scripts.recheck_readers` from the checkout. The [script](../../scripts/recheck_readers.py) uses the [original Ant protocol](../preregistration.md), [engineering amendment](../amendment-01.md) and [transfer design](../transfer-protocol.md). It works directly from stored data without policy or language inference. [Synthetic tests](../../tests/test_recheck_readers.py) exercise ties, signed zeros, tree thresholds and directional projections.

- **Separation.** Check frozen result hashes, allowing the recorded line-ending convention for text. Check that body reset seeds for pilot, discovery, validation and test do not overlap within each controller. This does not establish independence across training seeds.
- **Numerical prediction.** Recalculate discovery moments, follow the frozen native [tree branches](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) and average squared errors within trips. Check rotated losses against each stored bank and recompute the crossed intervals. These checks do not refit rotated trees. The [Ant advantage](../../results/ant-sb3/rules/summary.json) concerns this rule family and checkpoint. The [PPO car](../../results/transfer/car-ppo/score/summary.json) had the opposite sign, and the [PointMass interval](../../results/transfer/pointmass/score/summary.json) included zero.
- **Language.** Verify the discovery observations and frozen descriptions for {targets:,} native and control targets, reconstruct the held-out labels including the first [orthogonal rotation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html), and read the raw common-panel choices. Compare assigned and permuted scores with the registered paired resampling. The [Ant calibration](../../results/ant-sb3/language/calibrate/calibration.json) and separate [single-pair diagnostic](../../results/ant-single/language/calibrate/calibration.json) both failed. Pairs in one request share prompt context, so pair-level intervals may miss dependence among the answers. This check covers the common panels and synthetic calibrations. It does not rescore auxiliary sparse panels.
- **Interventions.** From recorded trajectories and bounded commands, recompute both directions of each swap, check no-change and whole-layer actions, rebuild discovery selection and matched peers, and resample whole resets for the selected contrasts. The [Ant short swaps](../../results/ant-sb3/steering/test/summary.json) fail the joint criterion. Transfer projections measure changes toward the donor command. They do not measure improvement in the task. The [ARS car](../../results/transfer/car-ars/edits/test/summary.json) lacks a match for one planned start, which remains outside the conditional estimate.

The [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) describes paired resampling. The [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) calls for identifying the source of variability. The interval calculations here condition on the trained agents and fixed protocols. They do not turn repeated observations into independent model training runs.
"""


if __name__ == "__main__":
    roots = [BASE / "ant-sb3", *(BASE / "transfer" / key for key in TRANSFER)]
    output = {folder.name: inspect(folder) for folder in roots}
    output["ant-single"] = calibration(BASE / "ant-single")
    path = BASE / "cpu-release/readers.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path("reports/reviews/reader-evidence.md").write_text(report(output), encoding="utf-8")
