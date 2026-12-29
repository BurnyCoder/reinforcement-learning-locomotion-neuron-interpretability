"""Check donor effects from archived actions without importing the intervention runner.

The protocol in reports/transfer-protocol.md defines a per-pair average and
a signed projection. Each reset contributes one observation, including zeros.
"""

from functools import lru_cache

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .motion_readout import measurements


def projections(actions, original):
    """Project onto a fresh donor axis in each direction. Identical goals give zero."""
    x = np.asarray(actions, float)
    baseline = x[:, original]
    axis = baseline[::-1] - baseline
    length = np.sqrt(np.sum(axis * axis, axis=-1, keepdims=True))
    axis = np.divide(axis, length, where=length > 0, out=np.zeros_like(axis))
    return np.einsum("ijk,ik->ij", x - baseline[:, None, :], axis)


def peer_order(positive, dose):
    """Count ties directly and choose the eight nearest other units by rank distance."""

    def rank(x):
        return np.array([np.sum(x < v) + 0.5 * np.sum(x == v) for v in x])

    p, d = rank(positive), rank(dose)
    dist = (p - p[:, None]) ** 2 + (d - d[:, None]) ** 2
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1, kind="stable")[:, :8].tolist()


@lru_cache(maxsize=3)
def draws(n):
    return np.random.default_rng([20261229, 703]).multinomial(n, [1 / n] * n, size=10000)


def verify_interval(vector, record):
    """Rebuild the registered multinomial bootstrap with integer counts."""
    n = len(vector)
    np.testing.assert_allclose(np.mean(vector), record["mean"], atol=1e-10)
    np.testing.assert_equal(np.count_nonzero(vector), record["nonzero"])
    if n < 32:
        np.testing.assert_equal(record["ci"], None)
    else:
        estimates = np.einsum("ij,j->i", draws(n), vector) / n
        np.testing.assert_allclose(np.quantile(estimates, [0.025, 0.975]), record["ci"], atol=1e-10)


def pair(data, widths, chosen):
    """Use stored bounded actions directly and group random perturbations by unit."""
    label = data["arm"]
    (base,) = np.flatnonzero(label == "original")
    x = data["action"]
    np.testing.assert_array_equal(x, data["commands"][:, :, 0])
    for name in ("sham", "whole"):
        ref = x[:, base] if name == "sham" else x[::-1, base]
        np.testing.assert_array_equal(x[:, label == name], np.repeat(ref[:, None], len(widths), axis=1))
    score = projections(x, base)
    np.testing.assert_allclose(score, data["projection"], atol=1e-12)
    take = label == "swap"
    ids = np.cumsum([0, *widths[:-1]])[data["layer"]] + data["unit"]
    count = sum(widths)
    np.testing.assert_array_equal(ids[take], np.arange(count))
    swaps = score[:, take].mean(0)
    dose = abs(np.diff(data["hidden"].astype(float), axis=0))[0]
    np.testing.assert_allclose(np.broadcast_to(dose, (2, count)), data["requested"][:, take], atol=1e-8)
    random = label == "random"
    indices = ids[random]
    masses = np.bincount(indices, minlength=count)
    expected = np.ones(count, int)
    for k in chosen:
        expected[k] = 8
    np.testing.assert_equal(masses, expected)
    np.testing.assert_allclose(
        data["realized"][:, random],
        np.broadcast_to(dose[indices], (2, len(indices))),
        rtol=2e-6,
        atol=2e-6,
    )
    controls = np.zeros(count)
    np.add.at(controls, indices, score[:, random].mean(0))
    late = {}
    for k in chosen:
        for name in ("swap", "random", "held_zero", "held_mean"):
            mask = (ids == k) & (label == name)
            np.testing.assert_equal(mask.sum(), 8 if name == "random" else 1)
            np.testing.assert_equal(data["long"][mask].all(), True)
            for outcome in ("steps", "hit", "speed", "fell"):
                original = data[outcome][:, base].mean()
                late[k, name, outcome] = data[outcome][:, mask].mean() - original
    return swaps, controls / masses, dose, late


def audit(root):
    """Recreate the screen and replay every selected contrast on held-out pairs."""
    n_total = 0
    selected = {}
    peers = []
    counts = {}
    for stage in ("discovery", "test"):
        folder = root / "edits" / stage
        summary = read(folder / "summary.json")
        widths = summary["widths"]
        if not (
            summary["complete"]
            and summary["key"] == root.name
            and len(summary["files"]) == summary["planned"]
        ):
            raise ValueError("Missing or incompatible records")
        records = []
        motion = []
        starts = []
        for i in range(summary["planned"]):
            name = f"start_{i:03d}.npz"
            if fingerprint(folder / name) != summary["files"][name]:
                raise ValueError("Changed paired record")
            with np.load(folder / name) as f:
                np.testing.assert_equal(i, int(f["index"]))
                np.testing.assert_equal(bool(f["matched"]), i not in summary["missing"])
                if not f["matched"]:
                    continue
                entries = {
                    k: f[k]
                    for k in (
                        "arm",
                        "layer",
                        "unit",
                        "commands",
                        "action",
                        "projection",
                        "hidden",
                        "requested",
                        "realized",
                        "long",
                        "hit",
                        "steps",
                        "speed",
                        "fell",
                        "early",
                        "trajectory",
                        "dt",
                    )
                }
                records.append(pair(entries, widths, selected))
                motion.append(measurements(root.name, entries, widths))
                n_total += entries["action"].shape[1] * 2
                starts.append(i)
        np.testing.assert_equal(len(records), summary["matched"])
        counts[stage] = len(records)
        if not records or not counts["discovery"]:
            continue
        swaps, control, dose = (np.array([r[i] for r in records]) for i in range(3))
        if stage == "discovery":
            offset = 0
            for layer, w in enumerate(widths):
                activity = read(root / f"rules/layer-{layer}.json")
                part = slice(offset, offset + w)
                rank = peer_order(np.array(activity["positive"]), np.median(dose[:, part], axis=0))
                peers.extend([[offset + j for j in group] for group in rank])
                mean = swaps[:, part].mean(axis=0)
                winner = int(np.argmax(mean))
                if mean[winner] > 0:
                    selected[offset + winner] = (layer, winner, rank[winner])
                offset += w
        np.testing.assert_array_equal(summary["peers"], peers)
        np.testing.assert_equal(len(summary["candidates"]), len(selected))
        effects = {
            "swap_projection": swaps,
            "over_random": swaps - control,
            "over_peers": swaps - swaps[:, np.array(peers)].mean(2),
        }
        raw = folder / "per_start.npz"
        if fingerprint(raw) != summary["effects_digest"]:
            raise ValueError("Changed start-level effects")
        with np.load(raw) as z:
            np.testing.assert_equal(z["index"], starts)
            for name in motion[0]:
                # The audit uses hypot for radius. Check each start, then retain
                # the archived last bits when verifying counts of exact zeros.
                values = z[name]
                np.testing.assert_allclose(
                    values, np.stack([m[name] for m in motion]), atol=1e-12, rtol=1e-9
                )
                effects[name] = values
            for name, array in effects.items():
                np.testing.assert_allclose(z[name], array, atol=1e-11)
                np.testing.assert_allclose(
                    [r[name] for r in summary["units"]], array.mean(0), atol=1e-11
                )
        for k, c in zip(selected, summary["candidates"], strict=True):
            np.testing.assert_equal((c["layer"], c["unit"], c["peers"]), selected[k])
            if stage == "test":
                for name, array in effects.items():
                    verify_interval(array[:, k], c["effects"][name])
                for i, arm, metric in records[0][3]:
                    if k == i:
                        v = np.array([r[3][i, arm, metric] for r in records])
                        verify_interval(v, c["outcomes"][arm][metric]["minus_original"])
    return {
        "key": root.name,
        "physical_fields": sorted(motion[0]) if motion else [],
        "matched": counts,
        "directions_and_arms": n_total,
        "selected": list(selected.values()),
        "verified": True,
    }
