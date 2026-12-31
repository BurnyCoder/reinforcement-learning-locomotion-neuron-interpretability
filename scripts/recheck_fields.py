"""Reconstruct the archived observation-name and sampling diagnostics on CPU."""

import json
import re
from datetime import UTC
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom, ortho_group

BASE = Path("results")
KEYS = ("ant-sb3", "car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")


def read(path):
    return json.loads(path.read_bytes())


def hidden(data, widths):
    """Concatenate raw layers without dropping any constant responses."""
    if "h" in data:
        return data["h"].reshape(-1, sum(widths))
    return np.hstack([data[f"h{i}"] for i in range(len(widths))])


def recordings(root, widths):
    """Compare every stored decision with the discovery reference value."""
    old = read(BASE / "activity-sampling" / (root.name + ".json"))
    stats = {}
    seen = set()
    full_x, full_y, trips = [], [], []
    ant = root.name == KEYS[0]
    for split, n in (("discovery", 256), ("validation", 128), ("test", 256)):
        with np.load(root / split / "sample.npz") as sample:
            y = hidden(sample, widths)
            x, starts = sample["obs"], sample["start"]
        if split == "discovery":
            discovery = x, y, starts
            ids = np.where((y == y[0]).all(axis=0))[0]
            roster = [(i, j) for i, w in enumerate(widths) for j in range(w)]
            assert [list(roster[j]) for j in ids] == old["units"]
            ref = y[0, ids]
            np.testing.assert_array_equal(ref, old["reference"])
        change, grids = [], []
        for i in range(n):
            with np.load(root / split / ("trips" if ant else "actor") / f"{i:04d}.npz") as f:
                z = hidden(f, widths)
                assert len(z) == max(1, len(f["action"])) and np.isfinite(z).all()
                grid = np.rint(np.linspace(0, len(z) - 1, min(len(z), 32))).astype(int)
                np.testing.assert_array_equal(z[grid], y[starts == i])
                obs = f["obs"]
                np.testing.assert_array_equal(obs[grid], x[starts == i])
                if ant and split == "test":
                    full_x.append(obs)
                    full_y.append(z)
                    trips.extend([i] * len(z))
                change.append(z[:, ids] != ref)
                grids.append(grid)
        p = old["splits"][split]
        assert p["starts"] == n and p["frames"] == sum(map(len, change)) and p["sampled"] == len(y)
        different = np.vstack(change).sum(axis=0)
        detected = np.stack([c.any(axis=0) for c in change]).sum(axis=0)
        sampled = (y[:, ids] != ref).any(axis=0)
        for a, b in [
            (different, p["different"]),
            (detected, p["trips"]),
            (sampled, p["sample_changes"]),
        ]:
            np.testing.assert_array_equal(a, b)
        seen.update(np.flatnonzero(different))
        timing = {t["index"]: t for t in p.get("timing", [])}
        assert set(timing) == set(np.flatnonzero(different))
        for j, t in timing.items():
            hits = np.concatenate([np.flatnonzero(c[:, j]) for c in change])
            assert np.array_equal(np.column_stack(np.unique(hits, return_counts=True)), t["hits"])
            assert sum(int(c[g, j].any()) for c, g in zip(change, grids)) == t["grid"]
            assert (
                sum(c[1 : g[1], j].sum() for c, g in zip(change, grids) if len(g) > 1) == t["first_gap"]
            )
            # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html
            expected = 0.0
            for c, g in zip(change, grids):
                if c[0, j] or c[-1, j]:
                    expected += 1
                elif c[:, j].any():
                    expected += hypergeom.sf(0, len(c) - 2, c[:, j].sum(), len(g) - 2)
            np.testing.assert_allclose(expected, t["random"], rtol=0, atol=1e-10)
        stats[split] = {
            "trips": n,
            "frames": p["frames"],
            "samples": len(x),
            "changed": int(sum(different > 0)),
            "grid_changed": int(sum(sampled)),
            "changed_frames": int(different.sum()),
        }
    test = (np.vstack(full_x), np.vstack(full_y), np.array(trips)) if ant else (x, y, starts)
    return discovery, test, {"constant": len(ids), "any_departure": len(seen), "splits": stats}


def targets(key, discovery, test, widths):
    """Rebuild the signed targets with the original float precision and random seeds."""
    x, h, starts = discovery
    w = 1 / np.bincount(starts)[starts] / len(np.unique(starts))
    mu = np.average(h, axis=0, weights=w)
    constant = np.ptp(h, axis=0) == 0
    mu[constant] = h[0, constant]
    sd = np.sqrt(np.average((h - mu) ** 2, axis=0, weights=w))
    native = (np.vstack([h, test[1]]) - mu) / np.where(constant, 1, sd)
    ant = key == KEYS[0]
    if ant:
        native = native.astype(np.float32)
    mixed = native.copy()
    for i, cols in enumerate(np.split(np.arange(len(sd)), np.cumsum(widths)[:-1])):
        valid = cols[~constant[cols]]
        entropy = [20261229] + ([] if ant else [599 + KEYS.index(key)]) + [1, i, 100]
        seed = np.random.SeedSequence(entropy).generate_state(1)[0]
        matrix = ortho_group.rvs(len(valid), random_state=np.random.default_rng(seed))
        mixed[:, valid] = native[:, valid] @ matrix
    z = np.hstack([native, mixed])
    d = z[: len(h)].astype(float)
    d -= np.average(d, axis=0, weights=w)
    d[:, np.ptp(d, axis=0) == 0] = 0
    signs = np.sign(d.T @ ((x - np.average(x, axis=0, weights=w)) * w[:, None]))
    return signs, z[len(h) :]


def names(root, plan):
    """Extract whole identifiers from the original JSON rule, ignoring other prose."""
    lists = []
    for i in range(2 * sum(plan["widths"])):
        answer = read(root / "language/write" / f"{i:04d}.json")["text"]
        try:
            record = json.loads(answer)
        except ValueError:
            record = {}
        valid = isinstance(record, dict) and all(
            isinstance(record.get(k), str) and record[k].strip()
            for k in ("rule", "exceptions", "prediction")
        )
        tokens = set(re.findall(r"\w+", record["rule"].casefold())) if valid else set()
        lists.append([j for j, v in enumerate(plan["names"]) if v.casefold() in tokens])
    assert lists == plan["selected"]
    return lists


def recheck(key):
    """Use every within-layer donor list rather than the published mean weight shortcut."""
    root = BASE / key if key == KEYS[0] else BASE / "transfer" / key
    folder = BASE / "rule-fields" / key
    plan = read(folder / "freeze.json")
    summary = read(folder / "summary.json")
    widths = plan["widths"]
    discovery, test, activity = recordings(root, widths)
    signs, target = targets(key, discovery, test, widths)
    np.testing.assert_array_equal(signs, plan["signs"])
    lists = names(root, plan)
    x, _, starts = test
    rng = np.random.default_rng([20261229, 2002, 2, 0])
    ids = rng.choice(np.unique(starts), 64, replace=False)
    rows = np.array([rng.choice(np.where(starts == i)[0]) for i in ids]).reshape(-1, 2)
    panel = root / "language/judge"
    np.testing.assert_array_equal(rows, read(panel / "inputs.json")["rows"])
    np.testing.assert_array_equal(starts[rows], summary["pairs"])
    a, b = rows.T
    truth = np.sign(target[a] - target[b]).T
    np.testing.assert_array_equal(truth, read(panel / "truth.json")["labels"])
    vote = (1 + signs[:, :, None] * truth[:, None, :] * np.sign(x[a] - x[b]).T) / 2
    own = np.full(truth.shape, 0.5)
    null = np.empty_like(own)
    for block in np.split(np.arange(len(lists)), np.cumsum(widths * 2)[:-1]):
        all_votes = vote[block]
        totals = np.zeros_like(own[block])
        for i, idx in enumerate(block):
            fields = lists[idx]
            if fields:
                scores = all_votes[:, fields].mean(axis=1)
                own[idx] = scores[i]
                totals += scores
            else:
                totals += 0.5
        null[block] = totals / len(block)
    for name, val in (("assigned", own), ("shuffled", null), ("uniform", vote.mean(axis=1))):
        np.testing.assert_allclose(val.mean(1), summary["per_target"][name], rtol=0, atol=1e-12)
    gains = (own - null).reshape(2, -1, len(rows)).mean(1)
    np.testing.assert_allclose(gains, summary["paired_gains"], rtol=0, atol=1e-12)
    draws = np.random.default_rng([20261229, 2002, 6, 0]).choice(len(rows), size=(10000, len(rows)))
    result = {}
    for name, metric in zip(("native", "rotated", "difference"), [*gains, gains[0] - gains[1]]):
        interval = np.percentile(metric[draws].mean(1), [2.5, 97.5])
        old = summary["estimates"][name]
        np.testing.assert_allclose(
            [metric.mean(), *interval], [old["gain"], *old["ci95"]], rtol=0, atol=1e-12
        )
        result[name] = {"gain": metric.mean(), "ci95": interval.tolist()}
    return {
        "targets": len(lists),
        "named": sum(map(bool, lists)),
        "distinct_resets": len(set(ids)),
        "fields": result,
        "activity": activity,
    }


if __name__ == "__main__":
    from datetime import datetime

    records = {}
    for key in KEYS:
        print(datetime.now(UTC), key, flush=True)
        records[key] = recheck(key)
    out = BASE / "cpu-release/fields.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
