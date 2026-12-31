"""Reconstruct registered contrasts directly from archived trials, without model execution.

Run from the root with uv run --frozen python scripts/verify_causal_claims.py.
No study scoring modules are imported. See reports/reviews/independent-causal-claims.md.
"""

import json
from functools import lru_cache
from math import cos
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata

ROOT = Path("results")
MASTER = 20261229


def read(path):
    """Load a frozen plan or published comparison, never a prior audit."""
    return json.loads(path.read_bytes())


def agree(actual, expected, tolerance=1e-10):
    """Avoid a pass on missing data or on relative errors in very large values."""
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite evidence")
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


@lru_cache(maxsize=12)
def draws(n, seed):
    """Keep the original random stream for exact statistical reproduction."""
    gen = np.random.default_rng([MASTER, *seed])
    if seed == (703,):
        return gen.multinomial(n, [1 / n] * n, size=10000) / n
    indices = gen.integers(n, size=(10000, n))
    return np.array([np.bincount(row, minlength=n) for row in indices]) / n


def compare(values, report, seed, family=1, *, distribution=None, mean=None):
    """Compare paired percentile estimates, including simultaneous limits when supplied.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
    """
    x = np.asarray(values, float)
    if distribution is None:
        distribution = draws(len(x), tuple(seed)) @ x
    point = float(np.mean(x)) if mean is None else float(mean)
    lo, hi, lower, upper = np.quantile(distribution, [0.025, 0.975, 0.05 / family, 0.95])
    agree(point, report["mean"])
    agree([lo, hi], next(report[k] for k in ("ci", "ci95", "interval") if k in report))
    out = {"mean": point, "ci": [lo, hi]}
    for k, v in (("lower", lower), ("upper", upper)):
        if k in report:
            agree(v, report[k])
            out[k] = v
    return out


def command_changes(actions):
    """Project onto the donor axis and independently measure Euclidean distance."""
    original = actions[:, :1].astype(float)
    donor = original[::-1]
    distance = np.linalg.norm(donor - original, axis=-1)
    dot = ((actions - original) * (donor - original)).sum(-1)
    projection = np.divide(dot, distance, out=np.zeros_like(dot), where=distance > 0)
    return projection, np.linalg.norm(actions - donor, axis=-1) > distance


def paired_data(folder, n, ant):
    """Check both directions before averaging. A reset contributes at most one pair."""
    records, missing = [], []
    for index in range(n):
        with np.load(folder / f"start_{index:03d}.npz") as f:
            agree(f["index"], index)
            if not ant and not f["matched"]:
                missing.append(index)
                continue
            labels = np.column_stack((f["arm"], f["layer"], f["unit"]))
            if not records:
                layout = labels
            np.testing.assert_array_equal(labels, layout)
            arm = labels[:, 0]
            action = f["action"]
            path = f["xy" if ant else "trajectory"]
            for value in (action, path, f["commands"]):
                agree(value[:, arm == "sham"] - value[:, :1], 0, 0)
            agree(action[:, arm == "whole"] - action[::-1, :1], 0, 1e-6 if ant else 0)
            if ant:
                goals = f["goals"]
                rel = goals - path[:, 0, 0]
                agree(rel @ rel.T, 25 * np.eye(2))
                axis = goals[::-1] - goals
                axis /= np.linalg.norm(axis, axis=1, keepdims=True)
                change = ((path[:, :, -1] - path[:, :1, -1]) * axis[:, None]).sum(-1)
                agree(change, f["d5"])
                extra = {"obs": f["obs"], "hidden": f["hidden"], "dose": f["dose"].mean(0)}
                body = f["seeds"][0]
            else:
                change, farther = command_changes(action)
                agree(change, f["projection"])
                extra = {"positive": change > 0, "positive_farther": (change > 0) & farther}
                body = f["reset_seed"]
            records.append(dict(effect=change.mean(0), body=body, **extra))
    summary = read(folder / "summary.json")
    if not records or missing != summary.get("missing", []):
        raise ValueError(f"Unaccounted reset in {folder}")
    result = {k: np.stack([r[k] for r in records]) for k in records[0]}
    agree(len(np.unique(result["body"])), len(records))
    return dict(result, arm=arm, layer=layout[:, 1].astype(int), unit=layout[:, 2].astype(int))


def sign_gain(test, model, layer, unit, permutations):
    """Traverse the archived CART splits independently on paired float32 inputs."""
    x = test["obs"].astype(np.float32)
    actual = np.sign(np.diff(test["hidden"][:, :, layer, unit].astype(float), axis=1)[:, 0])

    def score(i):
        rule = model["rules"][i]
        if rule is None:
            return np.full(len(x), 0.5)

        def leaf(node):
            feature = rule["feature"][node]
            if feature < 0:
                return model["mean"][i] + rule["value"][node] * model["std"][i]
            return np.where(
                x[..., feature].astype(float) <= rule["threshold"][node],
                leaf(rule["left"][node]),
                leaf(rule["right"][node]),
            )

        delta = np.diff(np.broadcast_to(leaf(0), x.shape[:2]), axis=1)[:, 0]
        return 0.5 + 0.5 * actual * np.sign(delta)

    return score(unit) - np.mean([score(i) for i in permutations], axis=0)


def steering(folder, ant=False):
    """Check discovery winners, then primary contrasts on different starts."""
    train = paired_data(folder / "discovery", 32, ant)
    test = paired_data(folder / "test", 128, ant)
    agree(len(np.intersect1d(train["body"], test["body"])), 0)
    plan = read(folder / "discovery/summary.json")["candidates"]
    published = read(folder / "test/summary.json")
    out = {"matched": len(test["body"]), "candidates": []}
    rng = np.random.default_rng([MASTER, 303])
    for frozen, record in zip(plan, published["candidates"], strict=True):
        layer, unit = frozen["layer"], frozen["unit"]
        agree([layer, unit, *frozen["peers"]], [record["layer"], record["unit"], *record["peers"]])
        choices = (train["arm"] == "swap") & (train["layer"] == layer)
        discovery = train["effect"][:, choices].mean(0)
        agree(unit, np.argmax(discovery))
        agree(discovery[unit], frozen["discovery_d5" if ant else "projection"])
        if discovery[unit] <= 0:
            raise ValueError("Nonpositive screen winner")
        local = test["layer"] == layer
        swap = local & (test["arm"] == "swap")
        own = swap & (test["unit"] == unit)
        peers = swap & np.isin(test["unit"], frozen["peers"])
        random = local & (test["unit"] == unit) & (test["arm"] == "random")
        agree([own.sum(), peers.sum(), random.sum()], [1, 8, 8])
        effect = test["effect"][:, own].ravel()
        data = {
            "d5" if ant else "swap_projection": effect,
            "over_peers": effect - test["effect"][:, peers].mean(1),
            "over_random": effect - test["effect"][:, random].mean(1),
        }
        row = {"layer": layer, "unit": unit}
        if ant:
            with np.load(folder.parent / "rules/stats.npz") as stats:
                rate = stats["positive"][layer]
            dose = np.median(train["dose"][:, choices], axis=0)
            ranks = rankdata(np.stack((rate, dose)), axis=1)
            distance = np.square(ranks - ranks[:, [unit]]).sum(0)
            distance[unit] = np.inf
            agree(np.argsort(distance, kind="stable")[:8], frozen["peers"])
            nulls = [rng.permutation(len(rate))[unit] for _ in range(100)]
            agree(nulls, frozen["null_units"])
            rules = read(folder.parent / f"rules/layer-{layer}.json")
            data["prediction"] = sign_gain(test, rules, layer, unit, nulls)
            row.update({k: compare(v, record["contrasts"][k], [304], 16) for k, v in data.items()})
            row["passes_contrasts"] = all(bool(row[k]["lower"] > 0) for k in data)
            agree(row["passes_contrasts"], record["passes_contrasts"])
        else:
            row.update({k: compare(v, record["effects"][k], [703]) for k, v in data.items()})
            for k in ("positive", "positive_farther"):
                row[k] = int(test[k][:, :, own].sum())
        out["candidates"].append(row)
    if ant:
        for key, name in (("pulse_interval", "whole"), ("goal_interval", "goal")):
            value = test["effect"][:, test["arm"] == name].mean(1)
            out[key] = compare(value, published[key], [304], 16)
        agree(out["pulse_interval"]["ci"][0] <= 0, published["low_sensitivity"])
    return out


def success_limit(difference):
    """Clopper–Pearson limits for gain and loss, each with a one-sided 2.5% tail.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html
    """
    diff = np.asarray(difference)
    gains = binomtest(int((diff == 1).sum()), len(diff)).proportion_ci()
    losses = binomtest(int((diff == -1).sum()), len(diff)).proportion_ci()
    return gains.low - losses.high


def panel(path, n, *keys):
    """Stack named measurements only, in original reset order."""
    data = {k: [] for k in keys}
    for i in range(n):
        with np.load(path / f"{i:03d}.npz") as f:
            for k in keys:
                data[k].append(f[k])
    return [np.stack(column) for column in data.values()]


def ant_clamps(posture):
    """Rebuild the two separate families and retain both unsuccessful tests."""
    root = ROOT / ("ant-posture" if posture else "ant-hold")
    key = "motion" if posture else "pose"
    seed = [963, 6] if posture else [902, 1]
    thresholds = [0.5, 0.09, 0.06, 9, 0.045, 15, 0.20] if posture else [0.5, 30, 0.8]
    chosen = read(root / "freeze.json")["chosen"]
    path = root / "replicate"
    values, stable, names, resets = panel(path, 128, key, "stable", "names", "reset")
    published = read(path / "summary.json")["outcomes"]
    broad, other = panel(root / "bearings", 64, key, "reset")
    agree(len(np.unique(np.r_[resets[:, 0], other[:, 0]])), len(resets) + len(other))
    exploratory = read(root / "bearings/summary.json")["outcomes"]
    output = {}
    for j, (c, ref, threshold) in enumerate(zip(chosen, published, thresholds, strict=True)):
        agree(c["index"], ref["candidate"]["index"])
        z = c["feature"] if posture else j
        x = c["sign"] * values[:, :, z]
        i = 1 + j * 20
        if not (names[:, i] == f"{j}_full").all():
            raise ValueError("Unexpected clamp order")
        agree(values[:, i + 1], values[:, 0], 0)
        rate = float(stable[:, i].mean())
        refs = ref["tests"] if posture else list(ref["contrasts"].values())
        targets = [x[:, 0], x[:, i + 4 : i + 12].mean(1), x[:, i + 12 : i + 20].mean(1)]
        tests = [
            compare(x[:, i] - y, record, seed, 3 * len(thresholds))
            for y, record in zip(targets, refs, strict=True)
        ]
        passed = all(t["lower"] > cut for t, cut in zip(tests, [threshold, 0, 0], strict=True))
        passed = bool(passed and (rate >= 0.9 or j == 6) and not c["diagnostic"])
        agree(passed, ref["passed"])
        full = exploratory[j]
        record = full["tests"][0] if posture else full["arms"]["full"]["effect"]
        effect = c["sign"] * (broad[:, j + 1, z] - broad[:, 0, z])
        circle = compare(effect, record, [963, 7] if posture else [902, 2], 3 * len(chosen))
        output[c["name"]] = {
            "passed": passed,
            "stable": rate,
            "against_intact_peers_random": tests,
            "full_circle_exploratory": circle,
        }
    return output


def foot():
    """Keep both histories, both target directions and all arms within each body."""
    root = ROOT / "foot-goal"
    (motion,) = panel(root / "bodies", 64, "motion")
    agree(motion[..., 1, :], motion[..., 0, :], 0)
    height = motion[..., 1].mean(1)
    effects = height - height[:, :, :1]
    east, south = effects[:, :, 2].T
    change = effects[:, 0] - effects[:, 1]
    paired = {
        "interaction": east - south,
        "east": east,
        "south_drop": -south,
        "over_peers": east - south - change[:, 4:12].mean(1),
        "over_random": east - south - change[:, 12:].mean(1),
    }
    published = read(root / "summary.json")
    estimates = {k: compare(v, published["contrasts"][k], [901, 8, 999], 5) for k, v in paired.items()}
    passed = {k: bool(t["lower"] > 0) for k, t in estimates.items()}
    agree(passed["interaction"], published["direction"])
    agree(passed["interaction"] and passed["east"] and passed["south_drop"], published["reversal"])
    agree(
        passed["interaction"] and passed["over_peers"] and passed["over_random"], published["controls"]
    )
    return dict(estimates, paired_reversals=int(((east > 0) & (south < 0)).sum()), bodies=len(east))


def pointmass():
    """Recompute angles of bootstrap means, never means of individual angles."""
    root = ROOT / "point-hold"
    directions = np.array([c["direction"] for c in read(root / "freeze.json")["candidates"]])
    (state,) = panel(root / "replicate", 128, "state")
    x = state[:, :, 80, :2] - state[:, :1, 80, :2]
    tests = read(root / "replicate/summary.json")["result"]["tests"]
    out = []
    for j, index in enumerate((1, 18)):
        data = x @ directions[j]
        for k, control in enumerate(
            [
                data[:, 0],
                data[:, index + 1 : index + 9].mean(1),
                data[:, index + 9 : index + 17].mean(1),
            ]
        ):
            out.append(compare(data[:, index] - control, tests[3 * j + k], [962], 7))

    def angle(pairs):
        a, b = pairs.reshape(-1, 2, 2).transpose(1, 0, 2)
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        return np.degrees(np.arctan2(abs(cross), (a * b).sum(1)))

    shifts = x[:, [1, 18]].reshape(len(x), 4)
    distribution = angle(draws(len(x), (962,)) @ shifts)
    out.append(
        compare(shifts, tests[-1], [962], 7, distribution=distribution, mean=angle(shifts.mean(0))[0])
    )
    passed = all(t["lower"] > c for t, c in zip(out, [0.015, 0, 0, 0.015, 0, 0, 60], strict=True))
    agree(passed, read(root / "replicate/summary.json")["result"]["pass"])
    return {"passed": bool(passed), "tests": out}


def hopper():
    """Use scheduled duration even when a branch falls before the time limit."""
    root = ROOT / "hopper-hold"
    x, fell, length, dt = panel(root / "trips", 64, "x", "fell", "length", "dt")
    speed = (np.take_along_axis(x, length[..., None], axis=-1)[..., 0] - x[:, :, 0]) / (
        1000 * dt[:, None]
    )
    agree(speed[:, 0], speed[:, 1], 0)
    output = []
    for i, published in zip((4, 21), read(root / "summary.json")["tests"], strict=True):
        controls = [speed[:, 0], speed[:, i + 1 : i + 9].mean(1), speed[:, i + 9 : i + 17].mean(1)]
        effects = [
            compare(speed[:, i] - v, r, [962], 6)
            for v, r in zip(controls, published["contrasts"], strict=True)
        ]
        additional = int((fell[:, i] & ~fell[:, 0]).sum())
        passed = additional == 0 and all(
            t["lower"] > v for t, v in zip(effects, [0.03, 0, 0], strict=True)
        )
        agree(passed, published["pass"])
        output.append({"passed": bool(passed), "new_falls": additional, "tests": effects})
    return output


def car_delay():
    """Average directions within each of the eligible starts in the exploratory study."""
    path = ROOT / "car-hold/controls"
    record = read(path / "summary.json")
    rows = []
    for f in sorted(path.glob("*.npz")):
        with np.load(f) as z:
            rows.append(z["arms"][:, :, 0].mean(0))
    steps = np.stack(rows)
    agree(len(steps), record["matched"])
    controls = {
        "original": steps[:, 0],
        "peer": steps[:, 2:10].mean(1),
        "random": steps[:, 10:].mean(1),
    }
    return {k: compare(steps[:, 1] - v, record["delay"][k], [952]) for k, v in controls.items()}


def sustained():
    """Each follow-up has its own comparison family. Preserve the exploratory labels."""
    return {
        "ant": ant_clamps(False),
        "posture": ant_clamps(True),
        "foot_goal": foot(),
        "pointmass": pointmass(),
        "hopper": hopper(),
        "car_exploratory": car_delay(),
    }


def car_replay(position, velocity, commands, cap):
    """Integrate the saved action tape. Test arrival before casting each state to float32.

    https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L111
    """
    if not 0 < len(commands) <= cap or not np.all(abs(commands) <= 1):
        raise ValueError("Invalid motor tape")
    for step, a in enumerate(commands.tolist(), 1):
        velocity += 0.0015 * a - 0.0025 * cos(3 * position)
        velocity = min(0.07, max(-0.07, velocity))
        position = min(0.6, max(-1.2, position + velocity))
        if position == -1.2 and velocity < 0:
            velocity = 0
        arrived = position >= 0.45 and velocity >= 0
        if (arrived and step < len(commands)) or (not arrived and step == len(commands) < cap):
            raise ValueError("Tape passed an arrival or stopped early")
        position, velocity = float(np.float32(position)), float(np.float32(velocity))
    return int(arrived), 100 * int(arrived) - 0.1 * np.square(commands.astype(float)).sum()


def circuit():
    """Reconstruct H4a after determining the winner from the validation curve alone."""
    root = ROOT / "ars-circuit"
    eligible = [
        (v["cost"]["total"], v["cost"]["original"], v["error"]["mean"], i, k)
        for i, (k, v) in enumerate(read(root / "validation/summary.json").items())
        if k.startswith(("partial-", "fit-")) and not v["failed"]
    ]
    choice = min(eligible)[-1]
    freeze = read(root / "freeze.json")
    published = read(root / "circuit/summary.json")
    if choice != freeze["choice"] or choice != published["choice"] or freeze["validation_failed"]:
        raise ValueError("Inconsistent validation selection")
    configs = ("original", choice)
    trials = read(root / "circuit/trials.json")
    agree([len(trials), len(set(freeze["seeds"]))], [256, 256])
    metrics = {
        k: {name: [] for name in ("error", "delay", "projection", "steps", "score", "hit")}
        for k in configs
    }
    misses = {k: {"intact": 0, "held": 0} for k in configs}
    for i, row in enumerate(trials):
        with np.load(root / f"circuit/{i:04d}.npz") as tape:
            agree([int(tape["index"]), int(tape["seed"])], [i, freeze["seeds"][i]])
            for name in configs:
                data = metrics[name]
                trial = row["arms"][name]
                error = abs(tape[name + "_shared"].astype(float) - tape["action"][:, 0]).mean() / 2
                commands = tape[name + "_actions"]
                hit, score = car_replay(*tape["state"][0].tolist(), commands, int(tape["cap"]))
                for k, v in {
                    "error": error,
                    "hit": hit,
                    "score": score,
                    "steps": len(commands),
                }.items():
                    agree(v, trial[k])
                    data[k].append(v)
                if row["matched"]:
                    # Check timeout cases separately. A capped delay can include non-arrivals.
                    for d, t in enumerate(row["matched"]["steps"]):
                        for label, suffix in (("intact", "suffix"), ("held", "held")):
                            hit, reward = car_replay(
                                *tape["state"][t].tolist(),
                                tape[f"{name}_{suffix}_{d}"],
                                int(tape["cap"]) - t,
                            )
                            stored = trial["suffix"][d][label]
                            agree([hit, reward], [stored["hit"], stored["score"]])
                            misses[name][label] += 1 - hit
                    delta = [
                        len(tape[f"{name}_held_{d}"]) - len(tape[f"{name}_suffix_{d}"]) for d in (0, 1)
                    ]
                    agree(delta, trial["delay"])
                    data["delay"].append(np.mean(delta))
                    data["projection"].append(np.mean(trial["projection"]))
    original, candidate = [metrics[k] for k in configs]
    success = success_limit(np.subtract(candidate["hit"], original["hit"]))
    report = published["results"][choice]
    agree(success, report["success_lower"])
    out = {
        "choice": choice,
        "success_lower": success,
        "arrivals": sum(candidate["hit"]),
        "original_arrivals": sum(original["hit"]),
        "resets": len(trials),
        "matched": len(candidate["delay"]),
        "visits": 2 * len(candidate["delay"]),
        "timeouts": misses,
    }
    for name in configs:
        out[name] = {}
        for key, x in metrics[name].items():
            if key == "hit":
                continue
            out[name][key] = compare(x, published["results"][name][key], [1604, 4, len(x)])
            if name == choice and key != "error":
                diff = np.subtract(x, original[key])
                out[key + "_diff"] = compare(diff, report[key + "_diff"], [1604, 4, len(x)])
    costs = [published["results"][k]["cost"]["total"] for k in configs]
    passed = (
        costs[1] < costs[0]
        and success > -0.05
        and out[choice]["error"]["upper"] < 0.05
        and all(out[k][test]["lower"] > 0 for k in configs for test in ("delay", "projection"))
    )
    agree(passed, published["passed"])
    return dict(out, passed=bool(passed))


def update_review(results):
    """Keep the review's numeric examples synchronized with the machine-readable output."""
    h3, holds, car = (results[k] for k in ("ant_h3", "sustained", "ars_circuit"))
    selected = car["choice"]
    checks = [
        ("Ant, whole layer", "signed displacement", h3["pulse_interval"]),
        ("Ant, sustained alternative goal", "signed displacement", h3["goal_interval"]),
        (
            "Ant, foot hold in forward sector",
            "tip height change",
            holds["posture"]["foot"]["against_intact_peers_random"][0],
        ),
        (
            "Ant, same hold across bearings",
            "tip height change",
            holds["posture"]["foot"]["full_circle_exploratory"],
        ),
        (
            "Ant, east minus south",
            "difference in tip height effects",
            holds["foot_goal"]["interaction"],
        ),
        ("PointMass", "angle of mean release shifts in degrees", holds["pointmass"]["tests"][-1]),
        ("MountainCar, replacement minus original", "steps to flag", car["steps_diff"]),
        ("MountainCar, replacement minus original", "return", car["score_diff"]),
        (
            "MountainCar, replacement minus original",
            "added decisions under suppression, capped",
            car["delay_diff"],
        ),
    ]
    table = ["| Contrast | Outcome | Mean | 95% interval |", "| --- | --- | ---: | ---: |"]
    for label, metric, r in checks:
        table.append(f"| {label} | {metric} | {r['mean']:.5g} | {r['ci'][0]:.5g} to {r['ci'][1]:.5g} |")
    arrivals = (
        f"On {car['resets']} unedited starts, the original and the replacement reached the flag "
        f"{car['original_arrivals']} and {car['arrivals']} times respectively. "
        f"Of {car['visits']} visits from {car['matched']} matched starts, the silenced "
        f"replacement timed out on {car['timeouts'][selected]['held']} and the silenced "
        f"original on {car['timeouts']['original']['held']}. Delay includes those timeouts."
    )
    table.extend(["", arrivals])
    point = results["transfer"]["pointmass"]["candidates"][1]
    example = (
        f"For PointMass layer {point['layer']}, unit {point['unit']}, the command moved farther "
        f"from the donor in {point['positive_farther']} of {point['positive']} individual "
        "swaps with positive projection."
    )
    path = Path("reports/reviews/independent-causal-claims.md")
    original = path.read_text(encoding="utf-8")
    updated = original
    for tag, text in [("causal-estimates", "\n".join(table)), ("projection-example", example)]:
        left, right = f"<!-- {tag} -->", f"<!-- end-{tag} -->"
        prefix, body = updated.split(left)
        _, suffix = body.split(right)
        updated = f"{prefix}{left}\n{text}\n{right}{suffix}"
    if updated != original:
        path.write_text(updated, encoding="utf-8", newline="\n")


def main():
    """Only save results after all checked records agree with the archived comparisons."""
    bodies = ("car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")
    results = {
        "ant_h3": steering(ROOT / "ant-sb3/steering", ant=True),
        "transfer": {p: steering(ROOT / "transfer" / p / "edits") for p in bodies},
        "sustained": sustained(),
        "ars_circuit": circuit(),
    }
    target = ROOT / "independent/causal_claims.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    update_review(read(target))
    print(f"Checked archived interventions and reconstruction. Evidence in {target}")


if __name__ == "__main__":
    main()
