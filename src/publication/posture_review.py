"""Independently verify the new Ant screen and physical outcomes from the archived data.

Reconstruct geometry with MuJoCo using no policy calls and no analytical leg
formula. Use direct paired resampling and a separate sort of screening scores.
The audit scope excludes regenerating the training archive or action distribution.
"""

import numpy as np
from scipy.stats import rankdata

from locomotion.freeze import fingerprint
from locomotion.runtime import read


def check_doses(tape, edit, length, steps):
    """Check signs as well as length on the valid commands of every direction."""
    expected = np.where(np.arange(40) < np.asarray(steps)[:, None], tape, 0.0)
    np.testing.assert_array_equal(edit, expected)
    np.testing.assert_allclose(length, np.abs(expected), rtol=3e-6, atol=5e-6)


def physical(model, qpos, start, axis):
    """Measure extrema from all collision objects, including the torso and proximal ends.

    https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-fwdposition
    """
    import mujoco as mj

    d = mj.MjData(model)
    body = model.body("torso").id
    distal = [model.geom(s + "_ankle_geom").id for s in ("left", "right", "third", "fourth")]
    caps = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
    z = np.empty((*qpos.shape[:2], model.ngeom))
    alignment = np.empty_like(z)
    up = np.empty((*qpos.shape[:2], 3))
    for a, frames in enumerate(qpos):
        for k, q in enumerate(frames):
            d.qpos[:] = q
            mj.mj_fwdPosition(model, d)
            z[a, k] = d.geom_xpos[:, 2]
            alignment[a, k] = d.geom_xmat[:, 8]
            up[a, k] = d.xmat[body, 6:]
    # The XML uses 'fromto'. Its local positive z points to the first point,
    # hence the distal center is at minus half-length from the geometry center.
    lower = (
        z[..., caps] - model.geom_size[caps, 0] - abs(alignment[..., caps]) * model.geom_size[caps, 1]
    )
    gap = np.minimum(lower.min(axis=-1), qpos[..., 2] - model.geom("torso_geom").size[0])
    tips = (
        z[..., distal]
        - model.geom_size[distal, 0]
        - alignment[..., distal] * model.geom_size[distal, 1]
    )
    displacement = qpos[:, -1, :2] - start[:2]
    lateral = axis[0] * displacement[:, 1] - axis[1] * displacement[:, 0]
    elevation = np.degrees(np.arctan2(up[..., :2], np.hypot(up[..., [1, 0]], up[..., 2:3])))
    fraction = (up[..., 2] < 0).mean(axis=1)
    heights = qpos[..., 2]
    stable = (heights.min(axis=1) >= 0.2) & (heights.max(axis=1) <= 1.0) & (fraction == 0)
    return np.column_stack(
        (
            lateral,
            tips.mean(axis=1),
            -heights.mean(axis=1),
            elevation.mean(axis=1),
            gap.max(axis=1),
            np.rad2deg(qpos[..., 7:15:2].mean(axis=1)),
            fraction,
        )
    ), stable


def repeat_test(paired, index):
    """Read each sampled difference directly instead of multiplying by frequencies."""
    draws = paired[index].mean(axis=1)
    return np.r_[paired.mean(), np.quantile(draws, [0.025, 0.975, 0.05 / 21])]


def inspect_screen(root):
    """Rebuild the order of selection independently from the recorded outcome surface."""
    lock = read(root / "freeze.json")
    screen = read(root / "screen/summary.json")
    if (
        fingerprint(root / "screen/summary.json") != lock["screen"]
        or lock["chosen"] != screen["chosen"]
    ):
        raise ValueError("Screen lock mismatch")
    with np.load(root / "levels.npz") as f:
        levels = dict(f)
    # Equal weight per start and an empirical inverse CDF as specified in the first protocol.
    with np.load(root.parent / "ant-sb3/discovery/sample.npz") as sample:
        starts = sample["start"]
        activity = sample["h"].reshape(len(starts), 1024).astype(float)
    w = 1.0 / np.bincount(starts)[starts] / len(np.unique(starts))
    peaks = activity.max(0)
    np.testing.assert_array_equal(
        levels["level"][:, [0, 2, 3]], np.stack([peaks * 0, peaks, peaks * 2], axis=1)
    )
    q = levels["level"][:, 1]
    if np.any(np.average(activity < q, axis=0, weights=w) > 0.995 + 1e-12) or np.any(
        np.average(activity <= q, axis=0, weights=w) < 0.995 - 1e-12
    ):
        raise AssertionError("Wrong quantile")
    np.testing.assert_array_equal(activity.min(0), levels["low"])
    np.testing.assert_array_equal(peaks, levels["high"])
    np.testing.assert_allclose(
        np.average(activity > 0, axis=0, weights=w), levels["positive"], atol=1e-14
    )
    for k in range(4):
        expected = np.average((activity - levels["level"][:, k]) ** 2, axis=0, weights=w) ** 0.5
        np.testing.assert_allclose(expected, levels["rms"][:, k], atol=1e-13)
    blocks = []
    stable = []
    for i in range(16):
        for b in range(0, 1024, 64):
            p = root / "screen" / f"{i:03d}_{b:04d}.npz"
            np.testing.assert_equal(screen["hashes"][p.name], fingerprint(p))
            with np.load(p) as f:
                np.testing.assert_equal(f["reset"], lock["source"]["resets"]["screen"][i])
                blocks.append(f["motion"] - f["base"])
                stable.append(f["stable"])
    delta = np.concatenate(blocks).reshape(16, 1024, 4, 14)
    healthy = np.concatenate(stable).reshape(16, 1024, 4).all(axis=0)
    used = {217, 802, 259}
    thresholds = (0.5, 0.09, 0.06, 9.0, 0.045, 15.0, 0.20)
    options = ([0], [1, 2, 3, 4], [5], [6, 7], [8], [9, 10, 11, 12], [13])
    for j, c in enumerate(lock["chosen"]):
        candidates = []
        for f in options[j]:
            for s in [1, -1] if j in (3, 5) else [1]:
                vals = delta[..., f] * s
                means = vals.mean(axis=0)
                scores = means - vals.std(axis=0, ddof=1)
                for i, k in np.ndindex(1024, 4):
                    if i in used or levels["high"][i] == levels["low"][i]:
                        continue
                    natural = levels["low"][i] <= levels["level"][i, k] <= levels["high"][i]
                    valid = means[i, k] > 0 and (j == 6 or healthy[i, k])
                    rank = (
                        0 if valid and natural and scores[i, k] > thresholds[j] else (1 if valid else 2)
                    )
                    candidates.append((rank, -scores[i, k], i, k, f, -s))
        rank, _, i, k, f, negative = min(candidates)
        if j == 0:
            i, k, f, negative, rank = 553, 2, 0, -1, 0
        np.testing.assert_equal(
            [c["index"], c["level_id"], c["feature"], c["sign"], c["diagnostic"]],
            [i, k, f, -negative, rank == 2],
        )
        np.testing.assert_equal(c["value"], levels["level"][i, k])
        x = -negative * delta[:, i, k, f]
        np.testing.assert_allclose(
            [c["screen_mean"], c["screen_sd"], c["score"]],
            [x.mean(), x.std(ddof=1), x.mean() - x.std(ddof=1)],
            atol=1e-12,
        )
        used.add(i)
    for c in lock["chosen"]:
        base = c["layer"] * 256
        ids = slice(base, base + 256)
        x = rankdata(levels["rms"][ids, c["level_id"]])
        y = rankdata(levels["positive"][ids])
        u = c["unit"]
        order = sorted(range(256), key=lambda j: ((x[j] - x[u]) ** 2 + (y[j] - y[u]) ** 2, j))
        np.testing.assert_equal([base + j for j in order if j + base not in used][:8], c["peers"])
    return {
        "source": fingerprint(root / "freeze.json"),
        "verified": True,
        "selected": len(lock["chosen"]),
        "combinations": int(delta[..., 0].size),
        "peers": sum(len(c["peers"]) for c in lock["chosen"]),
    }


def validate_arm(f, name, ix):
    """Check all three animated paths including pre-hold and recovery against stored actions."""
    states = f[name + "_state"]
    n = len(states) - 1
    np.testing.assert_equal(n, f["steps"][ix])
    np.testing.assert_array_equal(states[0], f["warm"][-1])
    np.testing.assert_array_equal(states[1:41, :15], f["qpos"][ix, : min(n, 40)])
    np.testing.assert_array_equal(f[name + "_actions"], f["commands"][ix, :n])
    distances = np.hypot(*(states[:, :2] - f["goal"]).T)
    np.testing.assert_equal((distances[:-1] <= 0.20).any(), False)
    np.testing.assert_equal(distances[-1] <= 0.20, f["arrival"][ix])
    np.testing.assert_equal(f[name + "_hit"], f["arrival"][ix])
    np.testing.assert_equal(f[name + "_healthy"], (states[1:, 2] >= 0.2) & (states[1:, 2] <= 1.0))


def check_start(model, folder, phase, i, digest, lock, bank):
    """Rebuild movements for every recorded hold, including peers and random controls."""
    trial = folder / phase / f"{i:03d}.npz"
    if fingerprint(trial) != digest:
        raise ValueError(f"Trial checksum mismatch {i}")
    with np.load(trial, allow_pickle=False) as rec:
        f = dict(rec)
    main = phase == "replicate"
    split = 6 if main else 7
    names = f["names"].tolist()
    count = 141 if main else 8
    np.testing.assert_equal([len(names), len(set(names))], [count, count])
    np.testing.assert_equal(f["reset"], lock["source"]["resets"][phase][i])
    span = np.pi / 12 if main else np.pi
    a = np.random.default_rng([20261229, 901, split, i, 1]).uniform(-span, span)
    axis = np.array([np.cos(a), np.sin(a)])
    np.testing.assert_allclose(f["axis"], axis, atol=1e-14)
    np.testing.assert_allclose(f["goal"] - f["warm"][0, :2], 9 * axis)
    motion, stable = physical(model, f["qpos"], f["warm"][-1], axis)
    np.testing.assert_allclose(motion, f["motion"], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(stable, f["stable"])
    np.testing.assert_allclose(f["length"], abs(f["edit"]), atol=5e-6, rtol=3e-6)
    if np.max(abs(f["commands"])) > 1.0 or not np.isfinite(f["commands"]).all():
        raise AssertionError("Invalid motor tape")
    validate_arm(f, "original", 0)
    variations = []
    selected = []
    for j, c in enumerate(lock["chosen"]):

        def ix(k, candidate=j):
            return names.index(f"{candidate}_{k}")

        full = ix("full")
        selected.append(full)
        validate_arm(f, "full" + str(j), full)
        n = min(f["steps"][full], 40)
        np.testing.assert_allclose(
            f["response"][full, :n] + f["edit"][full, :n], c["value"], atol=1e-10, rtol=0
        )
        targets = [np.array([0])]
        if main:
            validate_arm(f, "random" + str(j), ix("random0"))
            for key in ("commands", "qpos", "steps", "stable", "arrival"):
                np.testing.assert_array_equal(f[key][0], f[key][ix("sham")])
            peers = np.array([ix(f"peer{k}") for k in range(8)])
            rand = np.array([ix(f"random{k}") for k in range(8)])
            check_doses(f["edit"][full], f["edit"][rand], f["length"][rand], f["steps"][rand])
            for peer, arm in zip(c["peers"], peers, strict=True):
                stop = min(f["steps"][arm], 40)
                actual = f["response"][arm, :stop] + f["edit"][arm, :stop]
                np.testing.assert_allclose(actual, bank[peer, c["level_id"]], atol=1e-10, rtol=0)
            np.testing.assert_equal(f["edit"][ix("pulse"), 1:], 0)
            np.testing.assert_equal(f["edit"][ix("pulse"), 0], f["edit"][full, 0])
            half = ix("half")
            observed = f["response"][half, : min(40, f["steps"][half])].astype(float)
            expected = ((observed + c["value"]) / 2).astype(np.float32)
            np.testing.assert_array_equal(observed + f["edit"][half, : len(observed)], expected)
            targets.extend((peers, rand))
        v = motion[:, c["feature"]] * c["sign"]
        variations.append([v[full] - v[group].mean() for group in targets])
    return np.array(variations), stable[selected], float(np.max(np.abs(motion - f["motion"])))


def measure(folder, phase):
    """Every paired contrast uses all planned resets and the same resample indices."""
    from contextlib import closing

    from locomotion.ant import Ant

    lock = read(folder / "freeze.json")
    path = folder / phase / "summary.json"
    report = read(path)
    main = phase == "replicate"
    n, split, arms = (128, 6, 141) if main else (64, 7, 8)
    np.testing.assert_equal(report["lock"], fingerprint(folder / "freeze.json"))
    np.testing.assert_equal(report["arms"], arms)
    with np.load(folder / "levels.npz") as f:
        bank = f["level"]
    with closing(Ant()) as env:
        records = [
            check_start(env.env.model, folder, phase, i, report["hashes"][f"{i:03d}.npz"], lock, bank)
            for i in range(n)
        ]
    values = np.stack([r[0] for r in records])
    stable = np.stack([r[1] for r in records])
    np.testing.assert_allclose(values, report["values"], atol=1e-9, rtol=0)
    indices = np.random.default_rng([20261229, 963, split]).integers(n, size=(10000, n))
    flags = []
    for j, (row, c) in enumerate(zip(report["outcomes"], lock["chosen"], strict=True)):
        np.testing.assert_equal(c, row["candidate"])
        np.testing.assert_equal(stable[:, j].mean(), row["stable"])
        ok = (stable[:, j].mean() >= 0.9 or j == 6) and not c["diagnostic"]
        for k, t in enumerate(row["tests"]):
            np.testing.assert_equal(t["control"], ["original", "peers", "random"][k])
            original = repeat_test(values[:, j, k], indices)
            np.testing.assert_allclose(original, [t["mean"], *t["ci"], t["lower"]], atol=1e-9, rtol=0)
            target = [0.5, 0.09, 0.06, 9.0, 0.045, 15.0, 0.20][j] if k == 0 else 0
            np.testing.assert_equal(t["threshold"], target)
            np.testing.assert_equal(original[-1] > target, t["passed"])
            ok = ok and t["passed"]
        # The two central observations can be equidistant up to floating point.
        # The exact illustration rule uses the same archived paired differences.
        x = np.array(report["values"])[:, j, 0]
        np.testing.assert_equal(row["example"], np.argmin(abs(x - np.median(x))))
        np.testing.assert_allclose(row["example_shift"], values[row["example"], j, 0], atol=1e-9)
        np.testing.assert_equal(row["passed"], bool(ok) if main else None)
        flags.append(row["passed"])
    return {
        "verified": True,
        "source": fingerprint(path),
        "arms": n * arms,
        "kinematic_samples": 40 * n * arms,
        "max_motion_error": max(r[2] for r in records),
        "decisions": flags,
        "intervals": 7 * values.shape[2],
    }
