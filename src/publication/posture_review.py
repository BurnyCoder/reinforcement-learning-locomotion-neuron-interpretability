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
