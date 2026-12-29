"""Offline reanalysis of all replicated and full-circle motion contrasts.

Use SciPy's spatial transforms and bootstrap frequencies to independently
check the runner's quaternion expressions and direct resampling of rows.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from locomotion.ant import GOAL_THRESHOLD
from locomotion.freeze import fingerprint
from locomotion.runtime import read
from sustained.design import COUNTS, HOLD, MARGINS, MASTER


def interval(y, repeats):
    """Mean, ordinary interval and simultaneous lower bound for a reset contrast."""
    return [np.mean(y), *np.quantile(repeats @ y / len(y), [0.025, 0.975, 0.05 / 9])]


def audit_trace(f, key, ix):
    """Check all terminal poses, stability and displayed quantities against actual states."""
    q = f[key + "_state"]
    stop = min(HOLD, len(q) - 1)
    np.testing.assert_equal(len(q), 1 + f["steps"][ix])
    np.testing.assert_array_equal(q[-1, :3], f["end"][ix])
    hit = np.hypot(*(q[:, :2] - f["goal"]).T) <= GOAL_THRESHOLD
    np.testing.assert_equal(hit[:-1].any(), False)
    np.testing.assert_equal(hit[-1], f["arrival"][ix])
    np.testing.assert_equal(hit[-1], f[key + "_hit"])
    delta = q[stop, :2] - q[0, :2]
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html
    rot = Rotation.from_quat(q[: stop + 1, [4, 5, 6, 3]])
    turn = np.rad2deg(np.diff(np.unwrap(rot.as_euler("ZYX")[:, 0])).sum())
    left = np.linalg.det([f["axis"], delta])
    np.testing.assert_allclose([left, turn, -f["axis"].dot(delta)], f["pose"][ix], atol=1e-10)
    upright = np.all(rot.as_matrix()[:, 2, 2] >= 0)
    np.testing.assert_equal(upright and f[key + "_healthy"][:stop].all(), f["stable"][ix])


def audit(folder: Path, phase):
    """Each control draw belongs to exactly one candidate and one reset."""
    primary = phase == "replicate"
    split = 1 if primary else 2
    n = COUNTS[phase]
    root = folder / phase
    report = read(root / "summary.json")
    lock = read(folder / "freeze.json")
    np.testing.assert_equal(report["lock"], fingerprint(folder / "freeze.json"))
    np.testing.assert_equal(n, report["n"])
    rows = []
    stable = []
    k = 0
    for i in range(n):
        p = root / f"{i:03d}.npz"
        np.testing.assert_equal(fingerprint(p), report["hashes"][p.name])
        with np.load(p) as f:
            names = f["names"].tolist()
            np.testing.assert_equal(len(set(names)), 61 if primary else 4)
            np.testing.assert_equal(f["reset"], lock["resets"][phase][i])
            np.testing.assert_array_equal(f["warm"][-1], f["original_state"][0])
            np.testing.assert_allclose(f["goal"] - f["warm"][0, :2], 9 * f["axis"])
            audit_trace(f, "original", 0)
            k += 1
            for j, c in enumerate(lock["chosen"]):
                full = f"full{j}"
                audit_trace(f, full, names.index(f"{j}_full"))
                k += 1
                m = min(len(f[full + "_state"]) - 1, HOLD)
                actual = f[full + "_original"][:m] + f[full + "_dose"][:m]
                np.testing.assert_allclose(actual, c["value"], rtol=0, atol=1e-10)
                if primary:
                    other = f"random{j}"
                    audit_trace(f, other, names.index(f"{j}_random0"))
                    k += 1
                    m = min(len(f[other + "_state"]) - 1, HOLD)
                    np.testing.assert_allclose(
                        f[other + "_magnitude"][:m], abs(f[full + "_dose"][:m]), atol=5e-6, rtol=3e-6
                    )
                    for key in ("pose", "end", "arrival", "steps", "stable", "health_faults"):
                        data = f[key]
                        np.testing.assert_array_equal(data[0], data[names.index(f"{j}_sham")])
            rows.append(dict(zip(names, f["pose"], strict=True)))
            stable.append(dict(zip(names, f["stable"], strict=True)))

    rng = np.random.default_rng([MASTER, 902, split])
    counts = np.stack([np.bincount(r, minlength=n) for r in rng.integers(n, size=(10000, n))])
    decisions = []
    for j, r in enumerate(report["outcomes"]):
        c = lock["chosen"][j]
        np.testing.assert_equal(c, r["candidate"])
        target = f"{j}_full"
        stable_rate = np.mean([s[target] for s in stable])
        np.testing.assert_equal(stable_rate, r["arms"]["full"]["stable"])
        lowers = []
        for arm in ["original", "peer", "random"] if primary else ["original"]:
            refs = ["original"] if arm == "original" else [f"{j}_{arm}{i}" for i in range(8)]
            effect = np.array(
                [c["sign"] * (x[target][j] - np.mean([x[name][j] for name in refs])) for x in rows]
            )
            if arm == "original":
                idx = min(range(n), key=lambda i: abs(effect[i] - np.median(effect)))
                np.testing.assert_equal(idx, r["illustration"])
            saved = r["contrasts"][arm] if primary else r["arms"]["full"]["effect"]
            a = interval(effect, counts)
            np.testing.assert_allclose(a, [saved["mean"], *saved["ci"], saved["lower"]], atol=1e-10)
            lowers.append(a[-1])
        if primary:
            passed = (
                not c["diagnostic"]
                and stable_rate >= 0.9
                and lowers[0] > MARGINS[j]
                and min(lowers[1:]) > 0
            )
            np.testing.assert_equal(passed, r["passed"])
            decisions.append(bool(passed))
    return {
        "phase": phase,
        "source": fingerprint(root / "summary.json"),
        "resets": n,
        "traces": k,
        "arms": len(names) * n,
        "decisions": decisions,
    }
