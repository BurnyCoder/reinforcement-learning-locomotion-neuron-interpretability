"""Post-score integrity checks for H2, separate from the registered scorer.

Validate every raw request and answer after the complete panel has been
scored. The pattern counts below diagnose a reader that ignores descriptions.
They never select or filter neurons, prompts, models or controls.
"""

import hashlib
from itertools import pairwise
from statistics import median

import numpy as np

from locomotion import language
from locomotion.freeze import fingerprint, freeze
from locomotion.runtime import read

from .reader_audit import verify_panel


def summary_hash(path):
    """Keep the check stable after Git changes Windows line endings to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_rows(starts, rows):
    """The common panel reuses no reset and depends only on the start IDs."""
    if (
        rows.shape != (32, 2)
        or len(np.unique(starts[rows])) != rows.size
        or not np.array_equal(rows, language.pairs(starts))
    ):
        raise ValueError("Common pairs must be the fixed panel of 64 different starts")


def _points(truth, answers):
    """A valid answer earns one on agreement and half on a tie. Invalid earns zero."""
    return ((answers != 0) * (1.0 + truth * answers)) / 2


def gains(truth, choices, width=256, *, widths=None):
    """Reconstruct each permutation with row indices instead of shuffled responses."""
    n, m = truth.shape
    if widths is None:
        widths = (width,) * (n // (2 * width)) if width > 0 else ()
    if not widths or min(widths) <= 0 or 2 * sum(widths) != n or choices.shape != truth.shape:
        raise ValueError("Unbalanced layer, pair or basis counts")
    actual = _points(truth, choices)
    baseline = np.zeros_like(actual)
    draws = np.random.default_rng([20261229, 2002, 5, 0])
    # The second basis repeats the exact layer partition, including unequal widths.
    edges = np.cumsum([0, *widths, *widths])
    for start, stop in pairwise(edges):
        group = np.arange(start, stop)
        allocations = np.stack([draws.permutation(group) for _ in range(100)])
        baseline[group] = _points(truth[None, group], choices[allocations]).mean(axis=0)

    native, control = (actual - baseline).reshape(2, -1, m).mean(axis=1)
    effects = np.column_stack([native, control, native - control])
    blocks = np.random.default_rng([20261229, 2002, 6, 0]).integers(m, size=(10_000, m))
    ci = np.percentile(effects[blocks].mean(axis=1), [2.5, 97.5], axis=0)
    estimates = np.vstack([effects.mean(0), ci])
    return (
        actual,
        baseline,
        dict(zip(("native", "rotated", "difference"), estimates.T.tolist(), strict=True)),
    )


def profile(truth, choices, absent):
    """Count complete answer sequences, including any invalid slots as their own value."""
    _, counts = np.unique(choices, axis=0, return_counts=True)
    mask = truth != 0
    return {
        "targets": len(truth),
        "untied": int(mask.sum()),
        "always_first": int(np.all(choices == 1, axis=1).sum()),
        "always_second": int(np.all(choices == -1, axis=1).sum()),
        "answer_patterns": len(counts),
        "single_pattern_fraction": float(max(counts) / len(truth)),
        "same_as_absent": float(np.all(choices == absent, axis=1).mean()),
        "first_fraction": float((choices == 1).mean()),
        "valid": int((choices != 0).sum()),
    }


def _rows_and_labels(values, starts, inputs):
    """Regenerate the hidden answer key from the archived test trajectories."""
    rows = np.asarray(inputs["rows"])
    verify_rows(starts, rows)
    np.testing.assert_array_equal(starts[rows], inputs["starts"])
    a, b = values[rows[:, 0]], values[rows[:, 1]]
    labels = (a > b).astype(int) - (b > a).astype(int)
    return rows, labels.T


def _check_target(folder, entry, obs, values, starts, rows, batch):
    """Cover native, rotated, fixed wrong-description and sparse diagnostics."""
    i = entry["target"]
    target = folder / f"{i:04d}"
    record = read(target / "choices.json")
    if record["target"] != i:
        raise ValueError("Target order changed")
    description = entry["description"]
    timings = []

    def inspect(path, text, selected, predictions):
        if text:
            timings.extend(verify_panel(path, text, obs[selected], predictions, batch))
        else:
            np.testing.assert_array_equal(predictions, np.zeros(len(selected), dtype=int))

    inspect(target, description, rows, record["choices"])
    if ("wrong" in record) != (i % 256 == 0 and bool(description)) or ("sparse" in record) != entry[
        "sparse"
    ]:
        raise ValueError(f"Incorrect control assignment on target {i}")
    if "wrong" in record:
        reverse = f"The response is the negative of the following quantity. {description}"
        inspect(target / "wrong", reverse, rows, record["wrong"])
    if entry["sparse"]:
        extra = record["sparse"]
        rare = language.sparse_pairs(starts, values[:, i], entry["minimum"], i)
        if rare.tolist() != extra["rows"] or len(np.unique(starts[rare])) != rare.size:
            raise ValueError(f"Different or repeated sparse starts on target {i}")
        a, b = values[rare[:, 0], i], values[rare[:, 1], i]
        np.testing.assert_array_equal((a > b).astype(int) - (b > a).astype(int), extra["truth"])
        inspect(target / "sparse", description, rare, extra["choices"])
    return record["choices"], timings


def audit(root):
    """Refuse partial data. Recreate the language panels, then audit the estimates."""
    parent = root / "language"
    folder = parent / "judge"
    summary = read(parent / "summary.json")
    if not summary["complete"]:
        raise ValueError("This audit needs the complete scored panel")
    freeze(root)
    from locomotion.rules import language_data

    entries = read(parent / "frozen.json")["entries"]
    inputs = read(folder / "inputs.json")
    reader = read(parent / "reader.json")
    if (
        reader != inputs["reader"]
        or fingerprint(parent / "frozen.json") != inputs["frozen_sha256"]
        or fingerprint(parent / "calibrate/calibration.json") != inputs["calibration_sha256"]
    ):
        raise ValueError("Changed reader, description archive or calibration")
    obs, values, starts = language_data(root, "test")
    if inputs["test_sha256"] != language.digest(obs, values, starts):
        raise ValueError("The test input digest changed")
    rows, truth = _rows_and_labels(values, starts, inputs)
    np.testing.assert_array_equal(truth, read(folder / "truth.json")["labels"])
    batch = reader["batch_pairs"]
    absent = np.asarray(read(folder / "absent.json")["choices"])
    timings = verify_panel(folder / "absent", language.NONE, obs[rows], absent, batch)
    choices = np.zeros_like(truth)
    for i, entry in enumerate(entries):
        choices[i], cost = _check_target(folder, entry, obs, values, starts, rows, batch)
        timings.extend(cost)
    direct, shuffled, estimates = gains(truth, choices)
    for key, values in estimates.items():
        stats = summary[key]
        np.testing.assert_allclose(values, [stats["gain"], *stats["ci95"]], rtol=0, atol=1e-12)
    result = {}
    for key, ix in zip(("native", "rotated"), np.split(np.arange(len(truth)), 2), strict=True):
        result[key] = profile(truth[ix], choices[ix], absent)
        for metric, accuracy in (
            ("accuracy", direct[ix].mean()),
            ("shuffled_accuracy", shuffled[ix].mean()),
            ("no_description_accuracy", _points(truth[ix], absent).mean()),
        ):
            np.testing.assert_allclose(accuracy, summary[key][metric], rtol=0, atol=1e-12)
        if summary[key]["ties"] != truth[ix].size - result[key]["untied"]:
            raise ValueError("Incorrect tie count")
    seconds, tokens, output = zip(*timings, strict=True)
    return {
        **result,
        "estimates": estimates,
        "requests": len(timings),
        "seconds": sum(seconds),
        "seconds_median": median(seconds),
        "prompt_tokens": [min(tokens), max(tokens)],
        "output_tokens": [min(output), max(output)],
        "pair_blocks": len(rows),
        "verified": True,
        "summary_sha256": summary_hash(parent / "summary.json"),
    }
