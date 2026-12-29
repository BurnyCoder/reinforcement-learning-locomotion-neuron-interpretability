"""Audit the sustained-direction experiment without importing its selection or test code.

Use direct resampling of complete paired resets, a cosine for angular separation,
and rank counts (including ties) for the frozen selection. See reports/point-hold-protocol.md.
"""

import numpy as np


def derive_selection(x, delta):
    """Independently sort physical shifts and reconstruct every neighbor from pooled ranks."""
    data = np.asarray(x, dtype=np.float64)
    peak, low = np.max(data, axis=0), np.min(data, axis=0)
    freq = np.count_nonzero(data > 0, axis=0)
    rms = np.mean(np.square(peak - data), axis=0) ** 0.5
    average = np.mean(delta, axis=0)
    lengths = np.hypot(*average.T)
    scatter = np.sqrt(np.mean(np.sum((delta - average) ** 2, axis=-1), axis=0))
    scores = lengths - scatter
    ranking = sorted(
        (i for i in range(500) if peak[i] != low[i] and lengths[i] != 0), key=lambda i: (-scores[i], i)
    )
    if not ranking:
        return []
    first = ranking[0]
    selected = [first] + [i for i in ranking[1:] if np.dot(average[i], average[first]) <= 0][:1]
    result = []
    for i in selected:
        offset, end = (0, 300) if i < 300 else (300, 500)

        def ranks(values, start=offset, stop=end):
            """Compute twice each centered mid-rank so tied frequencies receive equal distances."""
            y = values[start:stop]
            return np.sign(y[:, None] - y[None, :]).sum(axis=1)

        features = np.column_stack([ranks(freq), ranks(rms)])
        difference = np.sum((features - features[i - offset]) ** 2, axis=1)
        others = sorted(
            (j for j in range(offset, end) if j not in selected and low[j] < peak[j]),
            key=lambda j: (difference[j - offset], j),
        )[:8]
        result.append(
            {
                "index": i,
                "layer": int(i >= 300),
                "unit": i - offset,
                "level": float(peak[i]),
                "direction": (average[i] / lengths[i]).tolist(),
                "mean": average[i].tolist(),
                "score": float(scores[i]),
                "peers": others,
            }
        )
    return result


def verify_record(row, phase, index, seed, binding, candidates):
    """Validate labels, shape, signs and start pairing before evaluating an effect."""
    np.testing.assert_equal(
        [int(row["index"]), int(row["seed"]), str(row["binding"])], [index, seed, binding]
    )
    n = 80 if phase == "screen" else 200
    labels = [-1]
    if phase == "replicate":
        for choice in candidates:
            labels += [choice["index"], *choice["peers"], *([choice["index"]] * 8)]
    elif phase == "screen":
        labels += list(range(500))
    elif phase == "pilot":
        labels *= 4
    else:
        raise ValueError(phase)
    a = len(labels)
    np.testing.assert_array_equal(row["ids"], labels)
    for k, shape in {
        "state": (a, n + 1, 4),
        "action": (a, n, 2),
        "prefix": (251, 4),
        "original": (250, 2),
        "dose": (a, 80),
        "outside": (a, 80),
        "norm_error": (a,),
    }.items():
        if row[k].shape != shape or not np.isfinite(row[k]).all():
            raise AssertionError(f"Corrupt {k}")
    if row["outside"].dtype != bool or any(np.abs(row[k]).max() > 1 for k in ("original", "action")):
        raise AssertionError("Invalid motor range or support indicator")
    np.testing.assert_array_equal(row["state"][:, 0], np.tile(row["prefix"][-1], (a, 1)))
    np.testing.assert_equal(row["dose"][0], 0)
    if np.any(row["norm_error"] < 0) or np.any(
        row["norm_error"] > 2e-5 * np.maximum(1, np.abs(row["dose"]).max(axis=1))
    ):
        raise AssertionError("Invalid perturbation length")
    if phase == "pilot":
        for key in ("state", "action", "dose", "outside", "norm_error"):
            np.testing.assert_array_equal(row[key], np.repeat(row[key][:1], 4, axis=0))
    if phase == "replicate":
        for h in (1, 18):
            np.testing.assert_array_equal(row["dose"][h + 9 : h + 17], np.tile(row["dose"][h], (8, 1)))


def angular(v):
    """Use normalized dot products rather than the primary determinant formula."""
    lengths = np.linalg.norm(v, axis=-1).prod(axis=-1)
    dot = (v[..., 0, :] * v[..., 1, :]).sum(axis=-1)
    cosine = np.divide(dot, lengths, out=np.ones_like(dot), where=lengths > 0)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def verify_estimates(state, outside, errors, chosen, result):
    """Reconstruct tests from the release positions and paired resampled vectors."""
    directions = np.array([c["direction"] for c in chosen])
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=1e-12)
    at = state[:, :, 80, :2]
    first = state[:, 0, 0, :2]
    last = state[:, :, -1, :2]
    reset = np.random.default_rng([20261229, 962]).integers(128, size=(10000, 128))
    full = at[:, [1, 18]] - at[:, :1]
    np.testing.assert_allclose(result["mean_shift"], full.mean(axis=0))
    projections = np.einsum("ntd,td->nt", full, directions)
    np.testing.assert_allclose(result["projection"], projections, atol=1e-12)
    distance = np.abs(projections - np.median(projections, axis=0)).sum(axis=1)
    np.testing.assert_equal(result["example"], int(distance.argmin()))
    fields = {
        "initial_in": np.mean((first**2).sum(axis=-1) <= 0.015**2),
        "command_count": 128 * 35 * 200,
        "n": 128,
        "max_norm_error": np.max(errors),
    }
    for k, v in fields.items():
        np.testing.assert_allclose(result[k], v, atol=1e-12)
    tests = []
    groups = {"original": [0]}
    for j, index in enumerate((1, 18)):
        groups[f"{j}-hold"] = [index]
        for comparator, ids, threshold in (
            ("original", [0], 0.015),
            ("peers", list(range(index + 1, index + 9)), 0),
            ("random", list(range(index + 9, index + 17)), 0),
        ):
            if comparator != "original":
                groups[f"{j}-{comparator}"] = ids
            gap = (at[:, index] - at[:, ids].mean(axis=1)) @ directions[j]
            tests.append((f"{j}-{comparator}", gap.mean(), gap[reset].mean(axis=1), threshold))
    tests.append(("angle", angular(full.mean(axis=0)), angular(full[reset].mean(axis=1)), 60.0))
    passed = []
    for (name, value, draws, cutoff), seen in zip(tests, result["tests"], strict=True):
        low, high, lower = np.percentile(draws, [2.5, 97.5, 5 / 7])
        np.testing.assert_equal(seen["label"], name)
        np.testing.assert_allclose(
            [seen["mean"], *seen["ci"], seen["lower"], seen["threshold"]],
            [value, low, high, lower, cutoff],
            rtol=0,
            atol=2e-6 if name == "angle" else 1e-11,
        )
        passed.append(bool(lower > cutoff))
        np.testing.assert_equal(seen["passed"], passed[-1])
    np.testing.assert_equal(result["pass"], all(passed))
    np.testing.assert_equal(sorted(groups), sorted(result["arms"]))
    for label, ix in groups.items():
        report = result["arms"][label]
        for which, data in [("at", at), ("after", last)]:
            inside = (data[:, ix] ** 2).sum(axis=-1) <= 0.015**2
            np.testing.assert_allclose(report[which], inside.mean(), atol=1e-12)
        for which, data in [("release_distance", at), ("residual", last)]:
            mean = np.sqrt(((data[:, ix] - data[:, :1]) ** 2).sum(axis=-1)).mean()
            np.testing.assert_allclose(report[which], mean, atol=1e-12)
        np.testing.assert_allclose(report["outside"], outside[:, ix].mean(), atol=1e-12)


def inspect_phase(root, phase):
    """Bind the physical evidence to canonical source digests, streams and fixed hypotheses."""
    import hashlib
    import json
    from pathlib import Path

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def read(path):
        return json.loads(path.read_bytes())

    p = root / phase / "summary.json"
    summary = read(p)
    source = summary["source"]
    n = {"pilot": 2, "screen": 16, "replicate": 128}[phase]
    np.testing.assert_equal(
        [summary["complete"], summary["phase"], summary["starts"]], [True, phase, n]
    )
    for name, h in source["files"].items():
        body = Path(name).read_bytes()
        if not name.endswith(".npz"):
            body = body.replace(b"\r\n", b"\n")
        np.testing.assert_equal(hashlib.sha256(body).hexdigest(), h)
    locked = phase != "pilot"
    chosen = []
    if locked:
        freeze = read(root / "freeze.json")
        np.testing.assert_equal(freeze["source"], source)
        np.testing.assert_equal(freeze["screen"], digest(root / "screen/summary.json"))
        chosen = freeze["candidates"]
        if phase == "replicate":
            np.testing.assert_equal(summary["freeze"], digest(root / "freeze.json"))
    arms = {"pilot": 4, "screen": 501, "replicate": 35}[phase]
    np.testing.assert_equal(summary["arms"], arms)
    codes = {"pilot": 0, "screen": 1, "replicate": 2}
    selected = chosen if phase == "replicate" else []
    signature = json.dumps([source, phase, selected], sort_keys=True).encode()
    binding = hashlib.sha256(signature).hexdigest()
    np.testing.assert_equal(binding, summary["binding"])
    np.testing.assert_equal(sorted(summary["hashes"]), [f"{i:03d}.npz" for i in range(n)])
    records = []
    for i, name in enumerate(sorted(summary["hashes"])):
        seed = int(np.random.SeedSequence([20261229, 961, codes[phase], i, 0]).generate_state(1)[0])
        np.testing.assert_equal(source["seeds"][phase][i], seed)
        path = root / phase / name
        np.testing.assert_equal(digest(path), summary["hashes"][name])
        with np.load(path, allow_pickle=False) as f:
            row = dict(f)
        verify_record(row, phase, i, seed, binding, selected)
        records.append([row[k] for k in ("state", "outside", "norm_error")])
    paths, indicators, errors = map(np.stack, zip(*records, strict=True))
    audit = {
        "verified": True,
        "source": digest(p),
        "phase": phase,
        "starts": n,
        "arms": n * arms,
        "actions": int(n * arms * (paths.shape[2] - 1)),
        "max_norm_error": float(errors.max()),
    }
    if phase == "screen":
        with np.load(root.parent / "transfer/pointmass/discovery/sample.npz", allow_pickle=False) as f:
            x = np.concatenate((f["h0"], f["h1"]), axis=1)
            np.testing.assert_array_equal(np.bincount(f["start"]), np.full(256, 32))
        shifts = paths[:, 1:, 80, :2] - paths[:, 0:1, 80, :2]
        independent = derive_selection(x, shifts)
        np.testing.assert_equal(len(independent) == 2, freeze["eligible"])
        for expected, seen in zip(independent, chosen, strict=True):
            np.testing.assert_equal(sorted(expected), sorted(seen))
            for k, v in expected.items():
                np.testing.assert_allclose(seen[k], v, rtol=0, atol=1e-12)
        audit.update(selection=digest(root / "freeze.json"), units=shifts.shape[1])
    if phase == "replicate":
        verify_estimates(paths, indicators, errors, chosen, summary["result"])
        audit.update(tests=len(summary["result"]["tests"]), selection=digest(root / "freeze.json"))
    return audit
