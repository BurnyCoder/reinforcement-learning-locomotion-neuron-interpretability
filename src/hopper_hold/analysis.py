"""Check each paired trial, preserve all controls and distinguish movement from return."""

import hashlib
import json

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import save_json

from .design import COUNT, DRAWS, ROOT, STEPS, TARGETS, locked
from .experiment import arms


def speed(progress, dt, cap):
    """Fixed-time displacement charges the lost time after falling."""
    return (progress[..., -1] - progress[..., 0]) / (dt * cap)


def changes(original, other):
    """Return a zero-based first motor change. Ignore sub-tolerance differences."""
    hits = np.flatnonzero(np.max(np.abs(original.astype(float) - other), axis=1) > 1e-6)
    return int(hits[0]) if hits.size else -1


def compare(target, source, peer, dense, new_fall, draws):
    """Resample starts, preserving the dependence across the three contrasts."""
    stats = []
    for label, control, threshold in (
        ("original", source, 0.03),
        ("peers", peer, 0.0),
        ("dense", dense, 0.0),
    ):
        d = target - control
        low, lo, hi = np.quantile(d[draws].mean(1), [0.05 / 6, 0.025, 0.975])
        stats.append(
            {
                "label": label,
                "mean": float(d.mean()),
                "ci": [float(lo), float(hi)],
                "lower": float(low),
                "threshold": threshold,
                "passed": bool(low > threshold),
            }
        )
    return {"contrasts": stats, "pass": not new_fall and all(r["passed"] for r in stats)}


def verify(f, index, plan):
    """Check branch equality, fall padding, finite trajectories and native rewards."""
    names = [a.name for a in arms(plan)]
    sig = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if (
        str(f["signature"]) != sig
        or int(f["seed"]) != plan["seeds"][index][0]
        or f["names"].tolist() != names
    ):
        raise ValueError("Invalid seed, labels or code")
    x, a, r = f["x"], f["action"], f["reward"]
    steps = f["length"]
    n = len(names)
    if x.shape != (n, STEPS + 1) or a.shape != (n, STEPS, 3) or r.shape != (n, STEPS):
        raise ValueError("Mismatched trip shape")
    if not all(
        np.isfinite(f[k]).all()
        for k in ("x", "positions", "action", "reward", "dose", "dt", "residual", "burst")
    ):
        raise ValueError("Invalid numeric recording")
    if (
        np.max(np.abs(a)) > 1
        or f["residual"] > 1e-5
        or np.any(steps < 1)
        or np.any(steps > STEPS)
        or np.any((steps < STEPS) & ~f["fell"])
        or np.ptp(x[:, 0])
        or float(f["dt"]) <= 0
    ):
        raise ValueError("Invalid branch")
    for field in ("x", "action", "reward", "fell", "length"):
        np.testing.assert_array_equal(f[field][0], f[field][1])
    idx = [names.index(k) for k in ("original", "dense-1-0", "target-1")]
    np.testing.assert_array_equal(x[idx], f["positions"][:, :, 0])
    after = np.arange(STEPS)[None, :] >= steps[:, None]
    if np.any(a[after]) or np.any(r[after]) or np.any(np.diff(x, axis=1)[after]):
        raise ValueError("Early stop did not freeze the terminal state")
    # Gym Hopper rewards healthy forward travel less 0.001 times squared effort.
    # https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/hopper_v3.py
    expected = np.diff(x, axis=1) / f["dt"] + 1 - 0.001 * np.square(a.astype(float)).sum(2)
    np.testing.assert_allclose(r[~after], expected[~after], atol=1e-7, rtol=0)
    return {
        "speed": speed(x, f["dt"], STEPS),
        "returns": r.sum(1),
        "fell": f["fell"],
        "steps": steps,
        "outside": f["outside"],
        "dose": f["dose"],
        "first": [changes(a[0], a[j]) for j in (2, 3)],
        "active": np.count_nonzero(f["burst"]),
        "dt": float(f["dt"]),
    }


def summarize(plan):
    """Include every reset and average controls within the same body before resampling."""
    records = []
    files = {}
    for i in range(COUNT):
        path = ROOT / f"trips/{i:03}.npz"
        with np.load(path, allow_pickle=False) as f:
            records.append(verify(dict(f), i, plan))
        files[path.name] = fingerprint(path)
    raw = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    if np.ptp(raw["dt"]):
        raise ValueError("Integration time changed")
    names = [a.name for a in arms(plan)]
    groups = {}
    for label in [
        "original",
        "sham",
        "grid",
        "burst",
        "target-0",
        "peer-0",
        "dense-0",
        "target-1",
        "peer-1",
        "dense-1",
    ]:
        ii = [i for i, name in enumerate(names) if name == label or name.startswith(label + "-")]
        if len(ii) != (DRAWS if label.startswith(("peer", "dense")) else 1):
            raise ValueError("Missing or repeated arm")
        groups[label] = ii
    avg = {k: raw["speed"][:, ix].mean(1) for k, ix in groups.items()}
    table = {}
    for label, ix in groups.items():
        total = raw["steps"][:, ix].sum()
        table[label] = {
            "speed": float(avg[label].mean()),
            "return": float(raw["returns"][:, ix].mean()),
            "falls": int(raw["fell"][:, ix].sum()),
            "n": COUNT * len(ix),
            "negative": float(raw["outside"][:, ix].sum() / total),
            "rms": float(np.sqrt(raw["dose"][:, ix].sum() / total)),
        }
    draws = np.random.default_rng([20261229, 962]).integers(COUNT, size=(10000, COUNT))
    tests = []
    for k, (layer, unit) in enumerate(TARGETS):
        target = avg[f"target-{k}"]
        falls = raw["fell"][:, names.index(f"target-{k}")] & ~raw["fell"][:, 0]
        result = compare(
            target, avg["original"], avg[f"peer-{k}"], avg[f"dense-{k}"], bool(falls.any()), draws
        )
        tests.append(dict(layer=layer, unit=unit, new_falls=int(falls.sum()), **result))
    d = avg["target-1"] - avg["original"]
    first = raw["first"]
    changed = (first >= 0).sum(0)
    burst = {
        "grid": int(changed[0]),
        "all": int(changed[1]),
        "first": first.tolist(),
        "pass": bool(changed[0] == 0 and changed[1] >= 0.9 * COUNT),
        "active": raw["active"].tolist(),
    }
    return {
        "complete": True,
        "files": files,
        "n": COUNT,
        "branches": len(names),
        "decisions": int(raw["steps"].sum()),
        "seconds": float(raw["dt"][0] * STEPS),
        "table": table,
        "per_start": {k: v.tolist() for k, v in avg.items()},
        "tests": tests,
        "burst": burst,
        "example": int(np.argmin(abs(d - np.median(d)))),
    }


def score():
    data = summarize(locked())
    save_json(ROOT / "summary.json", data)
    return data
