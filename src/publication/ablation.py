"""Independent paired checks of extended H3 arms, without changing inference.

See reports/experiments/ant/recovery.md. Use only after the entire paired
steering test is complete. Short exploratory trajectories have no d25 value.
"""

import numpy as np
from scipy.spatial.transform import Rotation

METRICS = ("d5", "d25", "steps", "hit", "fallen", "negative", "outside")
FIELDS = ("arm", "layer", "unit", "horizon", "mu", "action", "recovery", *METRICS)
INTERVENTIONS = ("swap", "mean", "zero", "held_mean", "held_zero")
LABEL = {
    "original": "Original",
    "goal": "New goal",
    "swap": "Swap",
    "mean": "Mean pulse",
    "zero": "Zero pulse",
    "held_mean": "Hold mean",
    "held_zero": "Hold zero",
    "random": "Random",
}


def rotation_degrees(left, right):
    """Shortest angle of a relative rotation. MuJoCo stores quaternions as wxyz.

    https://mujoco.readthedocs.io/en/2.3.7/modeling.html#frame-orientations
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.magnitude.html
    """
    lhs, rhs = np.broadcast_arrays(left, right)
    a = Rotation.from_quat(lhs.reshape(-1, 4), scalar_first=True)
    b = Rotation.from_quat(rhs.reshape(-1, 4), scalar_first=True)
    return np.rad2deg((a * b.inv()).magnitude()).reshape(lhs.shape[:-1])


def paired_differences(outcomes, reference):
    """Return one row per arm. Bootstrap entire starts with their references.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    contrast = outcomes - np.asarray(reference).reshape(len(outcomes), -1)
    rng = np.random.default_rng([20261229, 306])
    n = len(contrast)
    repetitions = rng.multinomial(n, np.full(n, 1 / n), size=10_000)
    intervals = np.quantile(repetitions @ contrast / n, [0.025, 0.975], axis=0)
    return np.column_stack([contrast.mean(axis=0), intervals.T])


def _arms(data, candidate):
    """Find every long arm by identity. Verify peer membership before pooling."""
    names, units = data["arm"], data["unit"]
    local = data["layer"] == candidate["layer"]
    own = local & (units == candidate["unit"])
    peers = candidate["peers"]
    if len(set(peers)) != 8 or candidate["unit"] in peers:
        raise ValueError("Invalid frozen peer group")
    result = {k: np.flatnonzero(names == k) for k in ("original", "goal")}
    for name in (*INTERVENTIONS, "random"):
        rows = np.flatnonzero(own & (names == name))
        result[name] = rows
        if name != "random":
            indices = np.flatnonzero(local & np.isin(units, peers) & (names == name))
            if sorted(units[indices]) != sorted(peers):
                raise ValueError(f"Peer mismatch for {name}")
            result[name + "_peers"] = indices[np.argsort(units[indices])]
    for k, ids in result.items():
        expected = 8 if k == "random" or k.endswith("_peers") else 1
        if len(ids) != expected or np.any(data["horizon"][ids] != 1000):
            raise ValueError(f"Missing long arms for {k}")
    return result


def summarize_start(data, candidate):
    """Reduce draws and both directions within one independent body reset."""
    groups = _arms(data, candidate)
    base, alt = groups["original"], groups["goal"]
    # Reversing the recipient and donor exchanges which goal is displayed.
    for key in ("hit", "steps", "fallen", "recovery", "action", "mu"):
        np.testing.assert_array_equal(data[key][:, base], data[key][::-1, alt])
    for arm in ("mean", "zero", "mean_peers", "zero_peers"):
        for key in ("action", "mu"):
            np.testing.assert_array_equal(
                data[key][:, groups[arm]], data[key][:, groups["held_" + arm]]
            )

    q = data["recovery"][:, :, :4]
    summary = {}
    for label, rows in groups.items():
        # A first hit before the recovery decision freezes the recorded pose.
        record = {k: float(data[k][:, rows].mean()) for k in METRICS}
        record["speed25"] = float(data["recovery"][:, rows, -1].mean())
        record["angle25"] = float(rotation_degrees(q[:, rows], q[:, base]).mean())
        for key, prefix in (("mu", "raw"), ("action", "motor")):
            values = data[key].astype(np.float64, copy=False)
            diff = np.abs(values[:, rows] - values[:, base]).mean(axis=(0, 1))
            record[prefix + "_mae"] = diff.tolist()
            record[key + "_mae"] = float(diff.mean())
        summary[label] = record
    return summary


def aggregate(starts, candidate):
    """Check all ordinary means against the runner and add paired intervals."""
    table = {}
    for arm, fields in starts[0].items():
        table[arm] = {k: np.mean([s[arm][k] for s in starts], axis=0).tolist() for k in fields}
        if arm != "goal":
            for key, mean in candidate["recovery"][arm].items():
                np.testing.assert_allclose(table[arm][key], mean, rtol=0, atol=1e-10)
    hits = np.array([[s[k]["hit"] for k in INTERVENTIONS] for s in starts])
    baseline = np.array([s["original"]["hit"] for s in starts])
    peers = np.array([[s[k + "_peers"]["hit"] for k in INTERVENTIONS] for s in starts])
    for ref, target in (("original", baseline), ("peers", peers)):
        for name, result in zip(INTERVENTIONS, paired_differences(hits, target), strict=True):
            table[name]["versus_" + ref] = result.tolist()
    # d25 is already the difference from the original in each direction.
    names = ("goal", "swap")
    shifts = np.array([[s[k]["d25"] for k in names] for s in starts])
    intervals = paired_differences(shifts, np.zeros(len(starts)))
    for name, result in zip(names, intervals, strict=True):
        table[name]["shift25"] = result.tolist()
    return table


def describe(report, candidate):
    """Show the motor, control and recovery differences without a second selection."""
    arms = candidate["extended"]
    report.section(f"Recovery for layer {candidate['layer']}, neuron {candidate['unit']}")
    rows = []
    for arm, label in LABEL.items():
        a = arms[arm]
        rows.append(
            [
                label,
                f"{a['mu_mae']:.4f}",
                f"{a['action_mae']:.4f}",
                f"{a['d25']:+.4f}",
                f"{a['speed25']:.2f}",
                f"{a['angle25']:.2f}",
                f"{a['steps']:.1f}",
                f"{a['hit']:.1%}",
                f"{a['fallen']:.1%}",
            ]
        )
    report.table(["Arm", "Raw", "Motor", "Shift", "Speed", "Angle", "Steps", "Hit", "Flag"], rows)
    _, low, high = arms["swap"]["shift25"]
    report.text(
        "At decision 25 the pointwise paired 95% interval for the swap's signed shift was "
        f"{low:+.4f} to {high:+.4f}."
    )
    random = arms["random"]
    report.text(
        f"Random perturbations made a coordinate negative in {random['negative']:.1%} of trials "
        f"and left a discovery range in {random['outside']:.1%}. "
        "Arrival differences below are in percentage points with pointwise paired 95% intervals."
    )
    rows = []
    for k in INTERVENTIONS:
        cells = [f"{v * 100:+.2f}" for ref in ("original", "peers") for v in arms[k]["versus_" + ref]]
        rows.append([LABEL[k], *cells])
    report.table(["Edit", "vs original", "Low", "High", "vs peers", "Low", "High"], rows)
