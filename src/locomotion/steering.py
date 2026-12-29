"""H3. Replay two destinations from each Ant reset and test one post-ReLU swap.

The independent unit is a reset. Archives retain both recipient directions,
all zero-dose swaps, and the inputs needed to reconstruct each intervention.
See reports/preregistration.md, H3, and the environment's goal equation at
https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L110-L118
"""

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from . import runtime
from .checkpoint import POLICY_SHA256

PHASES = {"pilot": (300, 2), "discovery": (301, 32), "test": (302, 128)}
MASTER = 20261229
STEPS = 1_000
HORIZON = 5


def paired_goals(origin, angle):
    """Construct equal-length goal offsets symmetric about a world axis."""
    e = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-e[1], e[0]])
    return origin + 5 / np.sqrt(2) * np.stack((e + n, e - n))


def shift(position, original, goals):
    """Project the paired movement difference onto the recipient-to-donor axis."""
    axis = goals[1] - goals[0]
    return (position - original) @ (axis / np.linalg.norm(axis))


def match_peers(unit, positive, median_change):
    """Nearest same-layer units by two average percentile ranks, then unit ID.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html
    """
    ranks = rankdata(np.column_stack((positive, median_change)), axis=0) / len(positive)
    distance = np.sum((ranks - ranks[unit]) ** 2, axis=1)
    distance[unit] = np.inf
    return np.argsort(distance, kind="stable")[:8]


def bounds(effects):
    """Resample rows of complete paired contrasts together. Never count arms as starts.

    Implements paired percentile resampling as in scipy.stats.bootstrap(paired=True).
    The simultaneous one-sided limit always uses the original 16 planned contrasts.
    """
    data = np.asarray(effects, dtype=float)
    if data.ndim != 2 or not len(data) or not np.isfinite(data).all():
        raise ValueError("Expected finite per-reset contrast vectors")
    rng = np.random.default_rng([MASTER, 304])
    indices = rng.integers(len(data), size=(10_000, len(data)))
    output = []
    for vector in data.T:
        estimates = vector[indices].mean(axis=1)
        lower, lo, hi = np.quantile(estimates, [0.05 / 16, 0.025, 0.975])
        output.append(
            dict(
                mean=float(vector.mean()),
                lower=float(lower),
                ci95=[float(lo), float(hi)],
                nonzero=int(np.count_nonzero(vector)),
            )
        )
    return output


class Arm(NamedTuple):
    """A fixed row shared by the two directions and by every reset in a phase."""

    name: str
    layer: int = -1
    unit: int = -1
    draw: int = 0
    horizon: int = HORIZON


def _arms(layers, width, phase, candidates):
    """Enumerate primary swaps and controls. Reuse existing swaps for matched peers."""
    full = STEPS if phase == "test" else HORIZON
    yield Arm("original", horizon=full)
    yield Arm("goal", horizon=full)
    for layer in range(layers):
        yield Arm("sham", layer)
        yield Arm("whole", layer)
        candidate = next((c for c in candidates if c["layer"] == layer), None)
        long_units = {candidate["unit"], *candidate["peers"]} if candidate else set()
        for unit in range(width):
            horizon = full if unit in long_units else HORIZON
            yield Arm("swap", layer, unit, horizon=horizon)
            if phase == "discovery":
                continue
            selected = candidate is not None and candidate["unit"] == unit
            for draw in range(8 if selected else 1):
                yield Arm("random", layer, unit, draw, full if selected else HORIZON)
            if unit in long_units or phase == "pilot":
                for name in ("zero", "mean", "held_zero", "held_mean"):
                    yield Arm(name, layer, unit, horizon=horizon)


def _edit(arm, recipient, donor, means, rng):
    """Return one patch vector and its Euclidean length in native activation units."""
    layer, unit = arm.layer, arm.unit
    original = recipient[layer]
    edited = original.copy()
    if arm.name == "whole":
        edited[:] = donor[layer]
    elif arm.name == "swap":
        edited[unit] = donor[layer, unit]
    elif arm.name == "random":
        # A normalized isotropic Gaussian has uniform direction on the sphere.
        direction = rng.standard_normal(len(original))
        dose = abs(donor[layer, unit] - original[unit])
        edited += direction * (dose / np.linalg.norm(direction))
    elif arm.name in ("mean", "held_mean"):
        edited[unit] = means[layer, unit]
    elif arm.name in ("zero", "held_zero"):
        edited[unit] = 0
    elif arm.name != "sham":
        raise ValueError(f"Unknown steering arm {arm.name}")
    return edited, float(np.linalg.norm(edited - original))


def _rollout(actor, env, action, horizon, held=None):
    """Use one changed first command, then close the loop until arrival or timeout.

    For the two sustained ablations only, keep replacing that specific unit.
    The prefix includes pre-action position and five post-action positions.
    """
    path = np.empty((horizon + 1, 2))
    commands = np.zeros((HORIZON, len(action)), dtype=action.dtype)
    path[0] = env.xy
    fallen = False
    for t in range(1, horizon + 1):
        if t <= HORIZON:
            commands[t - 1] = action
        obs, _, info = env.step(action)
        path[t] = env.xy
        fallen |= not info["healthy"]
        if t == 25 or (t < 25 and (info["hit"] or t == horizon)):
            recovery = np.r_[obs[1:5], np.linalg.norm(obs[13:15])]
        if info["hit"] or t == horizon:
            path[t + 1 :] = path[t]  # Absorb early hits for both movement endpoints.
            break
        action = actor.forward(obs, patch=held)[0]
    return path, recovery, t, bool(info["hit"]), fallen, commands


def _direction(actor, env, state, goals, hidden, actions, stats, arms, rng):
    """Run one recipient direction. The second row of each input is the donor."""
    records = []
    extended = []
    baseline = reference_short = None
    for arm in arms:
        if arm.name != "original" and baseline is None:
            raise ValueError("The original arm must precede all edits")
        env.restore(state)
        target = int(arm.name == "goal")
        x = env.set_goal(goals[target])
        dose = 0.0
        outside = negative = False
        held = None
        if arm.layer < 0:
            command, _, mu = actor.forward(x)
        else:
            layer = arm.layer
            edit, dose = _edit(arm, hidden[0], hidden[1], stats["mean"], rng)
            command, _, mu = actor.forward(x, patch=(layer, lambda _, value=edit: value))
            if arm.name == "random":
                negative = bool((edit < 0).any())
                outside = bool(((edit < stats["low"][layer]) | (edit > stats["high"][layer])).any())
            if arm.name == "whole":
                np.testing.assert_allclose(command, actions[1], atol=1e-6, rtol=0)
            if arm.name.startswith("held_"):

                def hold(h, i=arm.unit, value=edit[arm.unit]):
                    """Leave other coordinates free to respond at every decision."""
                    h = h.copy()
                    h[i] = value
                    return h

                held = (layer, hold)
        if arm.name == "original":
            np.testing.assert_array_equal(command, actions[0])
        # Reuse an identical trajectory for zero changes. Always rerun the sham
        # independently so a broken restore cannot silently appear to work.
        if arm.name in ("swap", "random", "mean", "zero") and np.array_equal(command, actions[0]):
            outcome = reference_short if arm.horizon == HORIZON else baseline
        else:
            outcome = _rollout(actor, env, command, arm.horizon, held)
        path, recovery, steps, hit, fallen, commands = outcome
        if arm.name == "original":
            baseline = outcome
            env.restore(state)
            env.set_goal(goals[0])
            reference_short = _rollout(actor, env, command, HORIZON)
            np.testing.assert_array_equal(reference_short[0], path[: HORIZON + 1])
            np.testing.assert_array_equal(reference_short[-1], commands)
        if arm.name == "sham":
            np.testing.assert_array_equal(commands, reference_short[-1])
            np.testing.assert_array_equal(path, reference_short[0])
        d5 = shift(path[HORIZON], baseline[0][HORIZON], goals)
        d25 = shift(path[25], baseline[0][25], goals) if arm.horizon >= 25 else np.nan
        if arm.horizon == STEPS:
            extended.append(path.astype(np.float32))
        records.append(
            dict(
                d5=d5,
                d25=d25,
                dose=dose,
                negative=negative,
                outside=outside,
                action=command,
                mu=mu,
                xy=path[: HORIZON + 1],
                recovery=recovery,
                steps=steps,
                hit=hit,
                fallen=fallen,
                commands=commands,
            )
        )
    arrays = {key: np.array([row[key] for row in records]) for key in records[0]}
    arrays["long_xy"] = np.asarray(extended)
    return arrays


def _trial(actor, env, phase, index, stats, candidates):
    """Keep the original discovery bodies but independently draw new paired targets."""
    stream = np.random.SeedSequence([MASTER, PHASES[phase][0], index])
    body, goal, axis, left, right = stream.spawn(5)
    if phase == "discovery":
        seeds = [runtime.seed(phase, index, channel) for channel in (0, 1)]
    else:
        seeds = [int(source.generate_state(1)[0]) for source in (body, goal)]
    env.reset(*seeds)
    state = env.snapshot()
    goals = paired_goals(env.xy, np.random.default_rng(axis).uniform(0, 2 * np.pi))
    obs = np.stack([env.set_goal(g) for g in goals])
    responses = [actor.forward(x) for x in obs]
    actions = np.stack([r[0] for r in responses])
    hidden = np.stack([r[1] for r in responses])
    layers, width = hidden.shape[1:]
    if phase == "pilot":
        stats = dict(mean=hidden.mean(0), low=hidden.min(0), high=hidden.max(0))
        width = min(4, width)
    elif hidden.shape[1:] != (4, 256):
        raise ValueError("The locked H3 design requires four 256-dimensional Ant layers")
    arms = list(_arms(layers, width, phase, candidates))
    a = _direction(actor, env, state, goals, hidden, actions, stats, arms, np.random.default_rng(left))
    b = _direction(
        actor,
        env,
        state,
        goals[::-1],
        hidden[::-1],
        actions[::-1],
        stats,
        arms,
        np.random.default_rng(right),
    )
    # Each row has a key (arm, layer, unit, draw), replicated in both directions.
    result = {k: np.stack([a[k], b[k]]) for k in a}
    for key, values in zip(("arm", "layer", "unit", "draw", "horizon"), zip(*arms)):
        result[key] = np.asarray(values)
    result.update(
        seeds=seeds,
        goals=goals,
        obs=obs,
        hidden=hidden,
        integration=getattr(state, "integration", np.empty(0)),
    )
    if not np.isfinite(result["d5"]).all():
        raise ValueError("Nonfinite steering outcome")
    return result


def _select(records, stats):
    """Freeze at most one candidate per layer using only discovery-side outcomes."""
    chosen = []
    rng = np.random.default_rng([MASTER, 303])
    for layer, rates in enumerate(stats["positive"]):
        mask = (records["arm"] == "swap") & (records["layer"] == layer)
        effect = records["d5"][:, :, mask].mean(axis=(0, 1))
        unit = int(np.argmax(effect))  # Rows are ordered by unit ID, including ties.
        if effect[unit] <= 0:
            continue
        typical = np.median(records["dose"][:, :, mask], axis=(0, 1))
        peers = match_peers(unit, rates, typical)
        # Only the assigned tree at the candidate's position enters H3.
        null_units = [int(rng.permutation(len(rates))[unit]) for _ in range(100)]
        chosen.append(
            dict(
                layer=layer,
                unit=unit,
                discovery_d5=float(effect[unit]),
                peers=peers.tolist(),
                null_units=null_units,
            )
        )
    return chosen


def _sign_advantage(records, candidate, models):
    """Check donor-minus-recipient signs on unseen inputs. Reversal gives the same score."""
    from .rules import predict

    layer, unit = candidate["layer"], candidate["unit"]
    hidden = records["hidden"][:, :, layer, unit]
    sign = np.sign(hidden[:, 1] - hidden[:, 0])
    paired = records["obs"].reshape(-1, 29)

    def correct(j):
        """A tied prediction or tied measured response gets half credit."""
        y = predict(models, layer, j, paired).reshape(-1, 2)
        return (1 + sign * np.sign(y[:, 1] - y[:, 0])) / 2

    scores = correct(unit)
    baseline = np.mean([correct(j) for j in candidate["null_units"]], axis=0)
    candidate.update(
        sign_accuracy=scores.mean(),
        shuffled_accuracy=baseline.mean(),
        jointly_inactive=int(np.all(hidden == 0, axis=1).sum()),
    )
    return scores - baseline


def _test(records, candidate, models):
    """Require the four registered contrasts, each averaged within independent resets."""
    layer, unit = candidate["layer"], candidate["unit"]
    local = records["layer"] == layer
    own = local & (records["unit"] == unit)
    swap = records["arm"] == "swap"
    peer = local & np.isin(records["unit"], candidate["peers"])
    shifts = records["d5"].mean(axis=1)
    d5 = shifts[:, swap & own].ravel()
    random = own & (records["arm"] == "random")
    if (peer & swap).sum() != 8 or random.sum() != 8:
        raise ValueError("All eight peer and random controls are required")
    effects = np.column_stack(
        (
            _sign_advantage(records, candidate, models),
            d5,
            d5 - shifts[:, swap & peer].mean(axis=1),
            d5 - shifts[:, random].mean(axis=1),
        )
    )
    contrasts = dict(zip(("prediction", "d5", "over_peers", "over_random"), bounds(effects)))
    candidate.update(
        d5=d5.mean(),
        contrasts=contrasts,
        passes_contrasts=all(item["lower"] > 0 for item in contrasts.values()),
    )
    # Separate long-horizon recovery, ablation and arrival from the early endpoint.
    summaries = {}
    for name in ("original", "swap", "random", "mean", "zero", "held_mean", "held_zero"):
        mask = records["arm"] == name
        groups = {"original": mask} if name == "original" else {name: mask & own}
        if name not in ("original", "random"):
            groups[name + "_peers"] = mask & peer
        for label, rows in groups.items():
            summaries[label] = {
                key: float(records[key][:, :, rows].mean())
                for key in ("d5", "d25", "steps", "hit", "fallen", "negative", "outside")
            }
            summaries[label]["speed25"] = float(records["recovery"][:, :, rows, -1].mean())
    candidate["recovery"] = summaries
    return effects


def _read_starts(paths, signature):
    """Load only score inputs. Trajectories and motor traces stay in the archives."""
    keys = (
        "d5",
        "d25",
        "dose",
        "hidden",
        "obs",
        "hit",
        "steps",
        "fallen",
        "negative",
        "outside",
        "recovery",
    )
    columns = {key: [] for key in keys}
    labels = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if str(data["signature"]) != signature:
                raise ValueError(f"Different steering design at {path}, refusing to mix runs")
            for key in ("arm", "layer", "unit", "draw", "horizon"):
                if key in labels:
                    np.testing.assert_array_equal(labels[key], data[key])
                labels[key] = data[key]
            for key in keys:
                columns[key].append(data[key])
    return labels | {key: np.stack(values) for key, values in columns.items()}


def _freeze(out, phase, root):
    """Lock inputs across interruptions, including control assignments before testing."""
    digest = hashlib.sha256(POLICY_SHA256.encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name("ant.py").read_bytes())
    digest.update(phase.encode())
    stats, candidates = {}, []
    if phase == "test":
        path = out.parent / "discovery" / "summary.json"
        discovery = runtime.read(path)
        if not discovery["complete"] or discovery["phase"] != "discovery":
            raise ValueError("Finish the separate H3 discovery screen before testing")
        candidates = discovery["candidates"]
        digest.update(path.read_bytes())
    if phase != "pilot":
        path = root / "rules" / "stats.npz"
        digest.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as archive:
            stats = {key: archive[key] for key in ("positive", "mean", "low", "high")}
        if phase == "test":
            expected, _, _ = _freeze(out.parent / "discovery", "discovery", root)
            if expected != discovery["signature"]:
                raise ValueError("Discovery and test steering inputs do not match")
    return digest.hexdigest(), stats, candidates


def run(actor, env, out: Path, phase: str, *, limit: int | None = None):
    """Write one atomic archive per reset. No selection or labels on partial screens."""
    root = out.parents[1]
    _, planned = PHASES[phase]
    count = planned if limit is None else min(limit, planned)
    if count <= 0:
        raise ValueError("At least one reset is required")
    signature, stats, candidates = _freeze(out, phase, root)
    paths = [out / f"start_{index:03d}.npz" for index in range(planned)]
    with threadpool_limits(limits=1, user_api="blas"):
        for index, path in enumerate(paths[:count]):
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    if str(data["signature"]) != signature or int(data["index"]) != index:
                        raise ValueError(f"Incompatible steering resume at {path}")
                continue
            result = _trial(actor, env, phase, index, stats, candidates)
            runtime.save_npz(path, **result, signature=signature, index=index)
            runtime.save_json(
                root / "status.json",
                dict(split=f"steering/{phase}", arm="paired", done=index + 1, planned=planned),
            )
            runtime.log(f"H3 {phase} completed paired reset {index + 1}/{planned}")
    completed = [path for path in paths if path.exists()]
    records = _read_starts(completed, signature)
    complete = len(completed) == planned
    ready = complete and phase == "test"
    arms = records["arm"]
    pulse = records["d5"][:, :, arms == "whole"].mean(axis=(1, 2))
    sustained = records["d5"][:, :, arms == "goal"].mean(axis=(1, 2))
    summary = dict(
        phase=phase,
        signature=signature,
        starts=len(completed),
        planned_starts=planned,
        complete=complete,
        verified=True,
        inference_ready=ready,
        candidates=candidates,
        units=int((arms == "swap").sum()),
        whole_layer_d5=pulse.mean(),
        whole_goal_d5=sustained.mean(),
    )
    if complete and phase == "discovery":
        summary["candidates"] = _select(records, stats)
    if complete and phase == "pilot":
        # Test that a true zero effect cannot accidentally earn a positive label.
        null = records["d5"][:, :, arms == "sham"].mean(axis=1)
        if any(item["lower"] > 0 for item in bounds(null)):
            raise ValueError("Null replay failed the H3 interval check")
        summary["null_check"] = True
    if ready:
        competent = bool(runtime.read(root / "test" / "summary.json")["competent"])
        pulse_ci, goal_ci = bounds(np.column_stack((pulse, sustained)))
        summary.update(
            competent=competent,
            pulse_interval=pulse_ci,
            goal_interval=goal_ci,
            low_sensitivity=pulse_ci["ci95"][0] <= 0,
        )
        for candidate in candidates:
            effects = _test(records, candidate, root / "rules")
            candidate["supported"] = (
                competent and goal_ci["ci95"][0] > 0 and candidate["passes_contrasts"]
            )
            runtime.save_npz(out / f"contrasts_layer_{candidate['layer']}.npz", effects=effects)
    runtime.save_json(out / "summary.json", summary)
    return summary
