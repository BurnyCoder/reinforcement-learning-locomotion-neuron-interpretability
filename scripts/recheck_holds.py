"""Reconstruct paired hold contrasts from archived trials without importing study code.

Run at the repository root with uv run --frozen python scripts/recheck_holds.py.
The protocols in reports/ specify the seeds, tails, arms and outcome directions.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

ROOT = Path("results")
equal = np.testing.assert_array_equal


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def records(folder, count):
    """Reject missing or extra trials rather than auditing a partial denominator."""
    paths = sorted((ROOT / folder).glob("*.npz"))
    equal(len(paths), count)
    if folder != "car-hold/controls":
        equal([int(p.stem) for p in paths], np.arange(count))
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            yield archive


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=False)


def median_choices(x, published):
    """Both middle ranks minimize exact distance to an even-sample median.

    Compare to the order statistics directly. A rounded midpoint can favor one
    member of the pair even when the protocol specifies the lower reset ID.
    """
    ordered = np.sort(x)
    left, right = ordered[[(len(x) - 1) // 2, len(x) // 2]]
    ids = np.flatnonzero((x == left) | (x == right))
    equal(published in ids, True)
    return {
        "published": published,
        "protocol": int(ids[0]),
        "central_values": [float(left), float(right)],
    }


def comparison(values, index, skip=0):
    """One row per start. Average each panel of eight within the start."""
    first = index + 1 + skip
    peer, random = np.split(values[:, first : first + 16], 2, axis=1)
    return values[:, index, None] - np.column_stack((values[:, 0], peer.mean(1), random.mean(1)))


def verify(rows, expected, seed, family, angle=None):
    """Resample whole rows following the paired percentile bootstrap.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    n = len(rows)
    indices = np.random.default_rng([20261229, *seed]).integers(n, size=(10000, n))
    means = rows.mean(0)
    draws = rows[indices].mean(1)
    if angle is not None:
        # The angle of the two means must be evaluated anew on each resample.
        def between(pair):
            a, b = pair[..., 0, :], pair[..., 1, :]
            return np.degrees(np.arctan2(np.abs(np.cross(a, b)), (a * b).sum(-1)))

        means = np.append(means, between(angle.mean(0)))
        draws = np.column_stack((draws, between(angle[indices].mean(1))))
    out = []
    for m, samples, saved in zip(means, draws.T, expected, strict=True):
        ci = np.percentile(samples, [2.5, 97.5])
        close([m, *ci], [saved["mean"], *saved["ci"]])
        item = {"mean": float(m), "ci": ci.tolist()}
        if family:
            lower = float(np.quantile(samples, 0.05 / family))
            close(lower, saved["lower"])
            item["lower"] = lower
        out.append(item)
    return out


def geometry(q):
    """Compute limb endpoints by composing 3-D rotations from Gymnasium's XML.

    https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml
    """
    pose = q.reshape(-1, 15)
    world = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    tip = []
    floor = pose[:, 2] - 0.25
    for leg, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        radial = np.array([x, y, 0]) / 5
        axis = np.array([-x * y, 1, 0]) / np.sqrt(2)
        hip = Rotation.from_euler("z", pose[:, 7 + 2 * leg])
        ankle = Rotation.from_rotvec(pose[:, 8 + 2 * leg, None] * axis)
        end = radial + hip.apply(radial + ankle.apply(2 * radial))
        for joint in (radial, radial + hip.apply(radial), end):
            height = pose[:, 2] + world.apply(joint)[:, 2] - 0.08
            floor = np.minimum(floor, height)
        tip.append(height)
    z = world.as_matrix()[:, 2, :]
    signals = np.column_stack(
        (
            *tip,
            -pose[:, 2],
            np.degrees(np.arcsin(z[:, :2])),
            floor,
            np.degrees(pose[:, 7:15:2]),
            z[:, 2] < 0,
        )
    ).reshape(*q.shape[:-1], 13)
    means = signals.mean(-2)
    means[..., 7] = signals[..., 7].max(-1)
    return means


def ant_trial(f, posture, count, main):
    """Use all stored poses, or the per-arm endpoints when only a subset has paths."""
    axis, warm, names = f["axis"], f["warm"], f["names"].tolist()
    close(f["goal"], warm[0, :2] + 9 * axis)
    normal = np.array([-axis[1], axis[0]])
    if posture:
        q = f["qpos"]
        left = (q[:, -1, :2] - warm[-1, :2]) @ normal
        measurements = np.column_stack((left, geometry(q)))
        close(measurements, f["motion"])
        measurements = f["motion"]  # Preserve the recorded last bit for sample ranking.
        commands = f["commands"]
        if main:
            for j in range(count):
                sham = names.index(f"{j}_sham")
                equal(commands[sham], commands[0])
                equal(q[sham], q[0])
    else:
        measurements = f["pose"]
        delta = f["xy"] - warm[-1, :2]
        close(measurements[:, 0], delta @ normal)
        close(measurements[:, 2], -delta @ axis)
    stable = f["stable"]
    for key in [k[:-6] for k in f.files if k.endswith("_state")]:
        path = f[key + "_state"]
        equal(path[0], warm[-1])
        idx = names.index(
            "original"
            if key == "original"
            else f"{key[-1]}_" + ("full" if key.startswith("full") else "random0")
        )
        held = path[:41]
        axes = Rotation.from_quat(held[:, [4, 5, 6, 3]]).as_matrix()
        upright = np.all(axes[1:, 2, 2] >= 0)
        healthy = (held[1:, 2] >= 0.2) & (held[1:, 2] <= 1)
        equal(stable[idx], upright and healthy.all())
        if not posture:
            yaw = np.unwrap(np.angle(axes[:, 0, 0] + 1j * axes[:, 1, 0]))
            close(np.degrees(yaw[-1] - yaw[0]), measurements[idx, 1])
        hits = np.linalg.norm(path[1:, :2] - f["goal"], axis=1) <= 0.2
        equal(hits[:-1].any(), False)
        equal(hits[-1], f["arrival"][idx])
    return measurements, stable


def ant(name, main):
    """Verify all control comparisons and exploratory full-circle estimates."""
    phase = name + ("/replicate" if main else "/bearings")
    posture = name == "ant-posture"
    seed = (963, 6 if main else 7) if posture else (902, 1 if main else 2)
    limits = [0.5, 0.09, 0.06, 9, 0.045, 15, 0.20] if posture else [0.5, 30, 0.8]
    chosen = read(name + "/freeze.json")["chosen"]
    raw = [ant_trial(f, posture, len(chosen), main) for f in records(phase, 128 if main else 64)]
    measurements, stable = map(np.stack, zip(*raw, strict=True))
    out = {}
    summary = read(phase + "/summary.json")["outcomes"]
    for j, (c, row, limit) in enumerate(zip(chosen, summary, limits, strict=True)):
        target = 1 + j * (20 if main else 1)
        y = measurements[:, :, c.get("feature", j)] * c["sign"]
        contrasts = comparison(y, target, 3) if main else y[:, [target]] - y[:, [0]]
        if posture:
            saved = row["tests"]
        elif main:
            saved = [row["contrasts"][k] for k in ("original", "peer", "random")]
        else:
            saved = [row["arms"]["full"]["effect"]]
        estimates = verify(contrasts, saved, seed, len(chosen) * 3)
        item = {"contrasts": estimates, "stable": float(stable[:, target].mean())}
        if main:
            # Use archived primary values for the exact ordering, after kinematic checks above.
            item["illustration"] = median_choices(
                contrasts[:, 0], row.get("example", row.get("illustration"))
            )
            ok = not c["diagnostic"] and (j == 6 or item["stable"] >= 0.90)
            item["passed"] = ok and all(
                r["lower"] > cutoff for r, cutoff in zip(estimates, [limit, 0, 0])
            )
            equal(item["passed"], row["passed"])
        out[c["name"]] = item
    return out


def ant_peers():
    """Rebuild activation levels and nearest neighbors using only discovery records."""
    with np.load(ROOT / "ant-sb3/discovery/sample.npz") as sample:
        starts = sample["start"]
        x = sample["h"].reshape(len(starts), -1).astype(float)
    _, ids, counts = np.unique(starts, return_inverse=True, return_counts=True)
    weights = 1 / (len(counts) * counts[ids])
    levels = np.zeros((x.shape[1], 4))
    levels[:, 2] = x.max(0)
    levels[:, 3] = 2 * levels[:, 2]
    for i, values in enumerate(x.T):
        order = np.argsort(values)
        p = np.searchsorted(np.cumsum(weights[order]), 0.995)
        levels[i, 1] = values[order[p]]
    excluded = set()
    panels = {}
    for name in ("ant-hold", "ant-posture"):
        with np.load(ROOT / name / "levels.npz") as stored:
            equal(levels[:, : stored["level"].shape[1]], stored["level"])
        targets = read(name + "/freeze.json")["chosen"]
        excluded.update(c["index"] for c in targets)
        for c in targets:
            u, k = c["index"], c["level_id"]
            equal(levels[u, k], c["value"])
            group = np.arange(256) + (u // 256) * 256
            layer = x[:, group]
            frequency = np.average(layer > 0, axis=0, weights=weights)
            # Squared distance has the same ranks as its nonnegative square root.
            mse = np.average((layer - levels[group, k]) ** 2, axis=0, weights=weights)
            ranks = rankdata(np.stack([frequency, mse]), axis=1)
            dist = ((ranks - ranks[:, [u % 256]]) ** 2).sum(0)
            banned = {u} if name == "ant-hold" else excluded
            peers = sorted(set(map(int, group)) - banned, key=lambda i: (dist[i % 256], i))[:8]
            equal(peers, c["peers"])
            panels[c["name"]] = peers
    return panels


def goal():
    """Keep both histories and both current directions together per body."""
    heights = []
    for f in records("foot-goal/bodies", 64):
        equal(f["obs"][:, 0, :-2], f["obs"][:, 1, :-2])
        close(f["obs"][:, :, -2:], [[[9, 0], [0, -9]]] * 2)
        q = f["qpos"]
        equal(q[:, :, 0], q[:, :, 1])
        commands = f["commands"]
        equal(commands[:, :, 0], commands[:, :, 1])
        metrics = geometry(q)
        close(metrics, f["motion"][..., 1:])
        heights.append(metrics[..., 0])
    cells = np.stack(heights).mean(1)
    east, south = (cells[:, :, 2] - cells[:, :, 0]).T
    change = cells[:, 0] - cells[:, 1]
    rows = np.column_stack(
        (
            east - south,
            east,
            -south,
            change[:, 2] - change[:, 4:12].mean(1),
            change[:, 2] - change[:, 12:].mean(1),
        )
    )
    s = read("foot-goal/summary.json")
    close(rows, s["by_body"])
    names = ("interaction", "east", "south_drop", "over_peers", "over_random")
    results = verify(rows, [s["contrasts"][k] for k in names], (901, 8, 999), 5)
    passed = [item["lower"] > 0 for item in results]
    equal(
        [passed[0], all(passed[:3]), passed[0] and all(passed[3:])],
        [s["direction"], s["reversal"], s["controls"]],
    )
    return {
        "contrasts": dict(zip(names, results, strict=True)),
        "illustration": median_choices(rows[:, 0], s["example"]),
    }


def car():
    """The two directional recipients contribute one paired observation per reset."""
    steps = []
    index = []
    for f in records("car-hold/controls", 127):
        idx = int(f["index"])
        index.append(idx)
        arms = f["arms"]
        with np.load(ROOT / f"car-hold/replay/{idx:03d}.npz") as baseline:
            for j in (0, 1):
                for k, label in ((0, "original"), (1, "held_zero"), (10, "random")):
                    source = f if k == 10 else baseline
                    equal(len(source[f"{j}_{label}_action"]), arms[j, k, 0])
                    equal(source[f"{j}_{label}_hit"], arms[j, k, 1])
        steps.append(arms[..., 0])
    s = read("car-hold/controls/summary.json")
    equal(sorted(set(range(128)) - set(index)), s["missing"])
    rows = comparison(np.stack(steps).mean(1), 1)
    labels = ("original", "peer", "random")
    estimates = verify(rows, [s["delay"][k] for k in labels], (952,), 0)
    delay = np.diff(np.stack(steps)[..., :2], axis=-1).squeeze(-1)
    i, j = np.unravel_index(abs(delay - np.median(delay)).argmin(), delay.shape)
    equal([index[i], j], s["illustration"])
    return {"contrasts": dict(zip(labels, estimates, strict=True)), "matched": len(index)}


def hopper():
    """Charge the full scheduled eight seconds even for an early fall."""
    speeds, falls, first = [], [], []
    for f in records("hopper-hold/trips", 64):
        x, length, action = f["x"], f["length"], f["action"].astype(float)
        close(f["dt"], 0.008)
        equal(action[0], action[1])
        equal(x[0], x[1])
        stop = x[np.arange(len(x)), length]
        equal(stop, x[:, -1])
        speeds.append((stop - x[:, 0]) / 8)
        falls.append(f["fell"])
        changed = (abs(action[2:4] - action[0]) > 1e-6).any(-1)
        first.append(np.where(changed.any(1), changed.argmax(1), -1))
    speeds, falls = np.stack(speeds), np.stack(falls)
    s = read("hopper-hold/summary.json")
    equal(first, s["burst"]["first"])
    grid, burst = (np.stack(first) >= 0).sum(0)
    equal(grid == 0 and burst >= 0.9 * len(first), s["burst"]["pass"])
    out = {"grid_changes": int(grid), "continuous_changes": int(burst)}
    for j, index in enumerate((4, 21)):
        rows = comparison(speeds, index)
        test = s["tests"][j]
        estimates = verify(rows, test["contrasts"], (962,), 6)
        new_falls = int((falls[:, index] & ~falls[:, 0]).sum())
        passed = not new_falls and all(t["lower"] > v for t, v in zip(estimates, [0.03, 0, 0]))
        equal([new_falls, passed], [test["new_falls"], test["pass"]])
        out[f"target_{j}"] = {"contrasts": estimates, "passed": passed, "new_falls": new_falls}
    out["illustration"] = median_choices(rows[:, 0], s["example"])
    return out


def point():
    """Reconstruct direction vectors on the screen, then use them unchanged."""
    chosen = read("point-hold/freeze.json")["candidates"]
    screen = np.stack([f["state"][:, 80, :2] for f in records("point-hold/screen", 16)])
    means = (screen[:, 1:] - screen[:, :1]).mean(0)
    directions = []
    for c in chosen:
        m = means[c["index"]]
        directions.append(m / np.linalg.norm(m))
        close(directions[-1], c["direction"])
    releases = []
    for f in records("point-hold/replicate", 128):
        positions = f["state"]
        equal(np.ptp(positions[:, 0], axis=0), np.zeros(4))
        equal(f["ids"][[1, 18]], [c["index"] for c in chosen])
        releases.append(positions[:, 80, :2])
    release = np.stack(releases)
    shift = release[:, [1, 18]] - release[:, :1]
    rows = np.column_stack([comparison(release @ directions[j], i) for j, i in enumerate([1, 18])])
    s = read("point-hold/replicate/summary.json")["result"]
    estimates = verify(rows, s["tests"], (962,), 7, angle=shift)
    passed = all(t["lower"] > v for t, v in zip(estimates, [0.015, 0, 0, 0.015, 0, 0, 60]))
    equal(passed, s["pass"])
    return {"contrasts": estimates, "passed": passed}


def main():
    """Leave published summaries and every original trajectory untouched."""
    report = {
        name: fn()
        for name, fn in [
            ("car-hold", car),
            ("hopper-hold", hopper),
            ("point-hold", point),
            ("foot-goal", goal),
        ]
    }
    panels = ant_peers()
    for name in ("ant-hold", "ant-posture"):
        report[name] = {key: ant(name, key == "replicate") for key in ("replicate", "bearings")}
        report[name]["peers"] = {key: panels[key] for key in report[name]["replicate"]}
    path = ROOT / "cpu-release/holds.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(report)} archived studies. Results in {path}")


if __name__ == "__main__":
    main()
