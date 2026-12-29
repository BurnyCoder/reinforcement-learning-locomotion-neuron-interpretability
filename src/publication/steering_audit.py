"""Offline reconstruction of the preregistered steering contrast and its controls.

Read discovery to check selection. Require the complete held-out set before any
test estimates. There are two directions per start but one bootstrap unit.
"""

from functools import lru_cache

import numpy as np

from locomotion.runtime import read


def geometry(goals, obs, origin):
    """The target can differ. The concatenated pose and velocity must be identical."""
    np.testing.assert_array_equal(obs[0, :-2], obs[1, :-2])
    delta = goals - origin
    np.testing.assert_allclose(delta, obs[:, -2:], atol=1e-12, rtol=0)
    np.testing.assert_allclose(delta @ delta.T, np.eye(2) * 25, atol=1e-12, rtol=0)


def expected_sign(truth, predicted):
    """Strictly correct, tied on either side, or strictly reversed."""
    truth = np.diff(truth, axis=1).ravel()
    estimate = np.diff(predicted, axis=1).ravel()
    return np.where((truth == 0) | (estimate == 0), 0.5, ((truth > 0) == (estimate > 0)).astype(float))


def peer_indices(unit, positive, typical):
    """Compute ranks directly by counting lower values and half the mass of ties."""

    def rank(x):
        delta = x[:, None] - x[None, :]
        return (delta > 0).sum(1) + 0.5 * (delta == 0).sum(1)

    points = np.column_stack([rank(positive), rank(typical)])
    distance = ((points - points[unit]) ** 2).sum(1)
    return sorted((i for i in range(len(points)) if i != unit), key=lambda j: (distance[j], j))[:8]


@lru_cache(maxsize=3)
def _multiplicities(n):
    """Convert the registered bootstrap index draws into counts per reset."""
    rows = np.random.default_rng([20261229, 304]).integers(n, size=(10000, n))
    return np.array([np.bincount(r, minlength=n) for r in rows], dtype=float)


def audit_bounds(values, rec):
    """Recompute the original simultaneous lower bound as well as both marginal limits."""
    n = len(values)
    draws = _multiplicities(n) @ values / n
    expected = [rec["lower"], *rec["ci95"]]
    np.testing.assert_allclose(
        np.quantile(draws, [0.05 / 16, 0.025, 0.975]), expected, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(values.mean(), rec["mean"], atol=1e-12, rtol=0)
    if np.count_nonzero(values) != rec["nonzero"]:
        raise ValueError("The number of nonzero effects changed")


def discovery(root):
    """Rebuild the largest positive response in each layer, plus all peer and null assignments."""
    path = root / "steering/discovery"
    saved = read(path / "summary.json")
    if not saved["complete"] or saved["starts"] != 32:
        raise ValueError("Incomplete discovery")
    rows = []
    for i in range(saved["starts"]):
        with np.load(path / f"start_{i:03d}.npz") as f:
            if f["index"] != i or str(f["signature"]) != saved["signature"]:
                raise ValueError("The discovery start belongs to a different design")
            geometry(f["goals"], f["obs"], f["xy"][0, 0, 0])
            mask = f["arm"] == "swap"
            index = f["layer"][mask] * 256 + f["unit"][mask]
            np.testing.assert_array_equal(index, np.arange(1024))
            amount = abs(np.diff(f["hidden"], axis=0)).reshape(-1)
            np.testing.assert_array_equal(f["dose"][:, mask], np.stack([amount, amount]))
            rows.append(np.stack([f["d5"][:, mask].mean(0), amount]))
    values = np.stack(rows).reshape(len(rows), 2, 4, 256)
    with np.load(root / "rules/stats.npz") as f:
        positive = f["positive"]
    rng = np.random.default_rng([20261229, 303])
    checked = []
    for layer, v in enumerate(values[:, 0].mean(0)):
        unit = int(np.argmax(v))
        if v[unit] <= 0:
            continue
        peers = peer_indices(unit, positive[layer], np.median(values[:, 1, layer], axis=0))
        null = [int(rng.permutation(256)[unit]) for _ in range(100)]
        row = saved["candidates"][len(checked)]
        if (layer, unit, peers, null) != (row["layer"], row["unit"], row["peers"], row["null_units"]):
            raise ValueError("Changed discovery winner, peers or shuffled trees")
        np.testing.assert_allclose(v[unit], row["discovery_d5"], atol=1e-12, rtol=0)
        checked.append(row)
    if checked != saved["candidates"]:
        raise ValueError("Unexpected additional candidate")
    return checked


def random_edits(data, stats, index):
    """Regenerate the matched random vectors and compare realized float32 lengths and flags."""
    kind = data["arm"]
    choose = kind == "random"
    a = data["layer"][choose]
    b = data["unit"][choose]
    hidden = data["hidden"]
    target = abs(hidden[0, a, b] - hidden[1, a, b])
    streams = np.random.SeedSequence([20261229, 302, index]).spawn(5)
    np.testing.assert_array_equal([r.generate_state(1)[0] for r in streams[:2]], data["seeds"])
    out = []
    for direction in (0, 1):
        gen = np.random.default_rng(streams[3 + direction])
        baseline = hidden[direction, a]
        x = gen.standard_normal(baseline.shape)
        edited = (baseline + x * (target / np.linalg.norm(x, axis=1))[:, None]).astype(np.float32)
        norm = np.linalg.norm(edited - baseline, axis=1)
        np.testing.assert_allclose(norm, data["dose"][direction, choose], atol=1e-7, rtol=2e-6)
        np.testing.assert_array_equal((edited < 0).any(1), data["negative"][direction, choose])
        outside = (edited < stats["low"][a]) | (edited > stats["high"][a])
        np.testing.assert_array_equal(outside.any(1), data["outside"][direction, choose])
        out.append(np.max(abs(norm - target)))
    return max(out)


def _signed_rows(root, candidate, obs, y):
    """Traverse each candidate's assigned and permuted trees at the recorded two-goal inputs."""
    from .heldout import tree_response

    model = read(root / f"rules/layer-{candidate['layer']}.json")

    def score(i):
        tree = model["rules"][i]
        xy = obs.reshape(-1, obs.shape[-1])
        z = tree_response(tree, xy) * model["std"][i] if tree else np.zeros(len(xy))
        return expected_sign(y, (z + model["mean"][i]).reshape(-1, 2))

    actual = score(candidate["unit"])
    shuffled = np.stack([score(i) for i in candidate["null_units"]]).mean(0)
    np.testing.assert_allclose(
        [actual.mean(), shuffled.mean()], [candidate["sign_accuracy"], candidate["shuffled_accuracy"]]
    )
    if int(np.all(y == 0, axis=1).sum()) != candidate["jointly_inactive"]:
        raise ValueError("Joint inactivity count changed")
    return actual - shuffled


def verify(root, result, measures):
    """Verify all candidate decisions from the archived actions, targets and fixed rules."""
    folder = root / "steering/test"
    if not result["inference_ready"] or result["starts"] != 128 or not result["complete"]:
        raise ValueError("Do not report partial steering comparisons")
    selected = discovery(root)
    if len(selected) != len(result["candidates"]):
        raise ValueError("Candidate count changed after discovery")
    obs, hidden, controls, differences = [], [], [], []
    with np.load(root / "rules/stats.npz") as f:
        stats = {k: f[k] for k in ("low", "high")}
    for i in range(result["starts"]):
        with np.load(folder / f"start_{i:03d}.npz") as handles:
            data = {
                name: handles[name]
                for name in (
                    "obs",
                    "hidden",
                    "goals",
                    "xy",
                    "d5",
                    "dose",
                    "draw",
                    "arm",
                    "layer",
                    "unit",
                    "negative",
                    "outside",
                    "seeds",
                )
            }
        geometry(data["goals"], data["obs"], data["xy"][0, 0, 0])
        obs.append(data["obs"])
        hidden.append(data["hidden"])
        controls.append([data["d5"][:, data["arm"] == arm].mean() for arm in ("whole", "goal")])
        differences.append(random_edits(data, stats, i))
        swap = data["arm"] == "swap"
        ids = data["layer"][swap] * 256 + data["unit"][swap]
        np.testing.assert_array_equal(ids, np.arange(1024))
        amount = abs(np.diff(data["hidden"], axis=0)).reshape(-1)
        np.testing.assert_array_equal(data["dose"][:, swap], np.stack([amount, amount]))
        for c in selected:
            own = (data["layer"] == c["layer"]) & (data["unit"] == c["unit"])
            np.testing.assert_array_equal(data["draw"][own & (data["arm"] == "random")], np.arange(8))
    for k, row in zip(("pulse_interval", "goal_interval"), np.array(controls).T, strict=True):
        audit_bounds(row, result[k])
    competence = read(root / "test/summary.json")["competent"]
    if result["competent"] != competence or result["low_sensitivity"] != (
        result["pulse_interval"]["ci95"][0] <= 0
    ):
        raise ValueError("Positive control gate changed")
    obs = np.stack(obs)
    hidden = np.stack(hidden)
    swap, random = np.swapaxes(np.stack(measures), 0, 1)
    for c, record in zip(selected, result["candidates"], strict=True):
        if any(record[k] != v for k, v in c.items()):
            raise ValueError("A candidate changed after discovery")
        layer, unit = c["layer"], c["unit"]
        sign = _signed_rows(root, record, obs, hidden[:, :, layer, unit])
        k = 256 * layer + unit
        own = swap[:, k]
        peers = swap[:, 256 * layer + np.array(c["peers"])].mean(1)
        effects = np.stack([sign, own, own - peers, own - random[:, k]]).T
        with np.load(folder / f"contrasts_layer_{layer}.npz") as saved:
            np.testing.assert_allclose(effects, saved["effects"], atol=1e-12, rtol=0)
        for label, vector in zip(
            ("prediction", "d5", "over_peers", "over_random"), effects.T, strict=True
        ):
            audit_bounds(vector, record["contrasts"][label])
        passes = all(contrast["lower"] > 0 for contrast in record["contrasts"].values())
        expected = passes and competence and result["goal_interval"]["ci95"][0] > 0
        if record["passes_contrasts"] != passes or record["supported"] != expected:
            raise ValueError("The steering conclusion differs from the declared criteria")
    return {
        "verified": True,
        "candidates": len(selected),
        "max_dose_error": float(max(differences)),
        "contrasts": 4 * len(selected),
        "resamples": len(_multiplicities(len(obs))),
    }
