"""Causal transfer experiments from two physical observations of one unmodified trip.

Replaying a stored prefix or integration state is essential: a new observation
alone cannot recover solver state, hidden coordinates or terrain contacts.
"""

from typing import NamedTuple

import numpy as np

from .matching import projection


class Arm(NamedTuple):
    name: str
    layer: int = -1
    unit: int = -1
    draw: int = 0
    long: bool = False


def arms(widths, selected):
    """Reuse the ordinary single-neuron swaps for the matched peers."""
    yield Arm("original", long=True)
    for i, width in enumerate(widths):
        here = next((c for c in selected if c["layer"] == i), None)
        yield Arm("sham", i)
        yield Arm("whole", i)
        for j in range(width):
            chosen = here is not None and j == here["unit"]
            extended = chosen or (here is not None and j in here["peers"])
            yield Arm("swap", i, j, long=extended)
            for draw in range(8 if chosen else 1):
                yield Arm("random", i, j, draw, chosen)
            if chosen:
                for name in ("zero", "mean", "held_zero", "held_mean"):
                    yield Arm(name, i, j, long=True)


def edit(arm, original, donor, mean, rng):
    """One donor scalar or an isotropic random direction of the same requested norm."""
    h = original.copy()
    j = arm.unit
    if arm.name == "whole":
        h[:] = donor
    elif arm.name == "swap":
        h[j] = donor[j]
    elif arm.name == "random":
        requested = abs(float(donor[j]) - float(h[j]))
        axis = rng.standard_normal(len(h))
        h += axis * (requested / np.linalg.norm(axis))
        return h, requested
    elif arm.name in ("mean", "held_mean"):
        h[j] = mean[j]
    elif arm.name in ("zero", "held_zero"):
        h[j] = 0
    elif arm.name != "sham":
        raise ValueError(f"Unknown intervention {arm.name}")
    return h, float(np.linalg.norm(h.astype(float) - original))


def checkpoints(env, trial, steps):
    """Generate the two recipient states by exact replay of the original prefix."""
    obs = env.reset(int(trial["seed"]))
    saved = []
    for t in range(int(max(steps)) + 1):
        if not (
            np.array_equal(obs, trial["obs"][t]) and np.array_equal(env.state(), trial["state"][t])
        ):
            raise ValueError(f"Replay differs from original at decision {t}")
        if t in steps:
            saved.append(env.snapshot())
        if t < steps[-1]:
            obs = env.step(trial["action"][t]).obs
    if len(saved) != 2:
        raise ValueError("Both recipient states are required")
    return saved


def _follow(env, actor, anchor, action, long, held):
    """Apply one command then run in closed loop, retaining the registered five-decision window."""
    env.restore(anchor)
    start = env.t
    limit = env.cap - start if long else 5
    initial = env.state()
    state = np.empty((6, len(initial)), float)
    state[0] = initial
    path = np.empty((6, env.width), float)
    commands = np.zeros((5, env.motors), np.float32)
    steps = hits = 0
    first = -1
    closest = np.inf
    crossed = False
    for steps in range(1, limit + 1):
        if steps <= 5:
            commands[steps - 1] = action
        outcome = env.step(action)
        if steps <= 5:
            state[steps] = outcome.state
            path[steps] = outcome.obs
        if outcome.arrived:
            hits += 1
            if first < 0:
                first = steps
        if env.key == "pointmass":
            closest = min(closest, np.linalg.norm(outcome.state[:2]))
            crossed |= outcome.state[:2] @ initial[:2] < 0
        if outcome.done or steps == limit:
            break
        trace = actor.trace(outcome.obs)
        action = trace.action
        if held is not None:
            layer, unit, value = held
            changed = trace.hidden[layer].copy()
            changed[unit] = value
            action = actor.resume(layer, changed)[1]
    if steps < 5:
        state[steps + 1 :] = outcome.state
        path[steps + 1 :] = outcome.obs
    result = {
        "commands": commands,
        "early": path[1:].copy(),
        "trajectory": state,
        "steps": steps,
        "first": first,
        "hit": first >= 0,
        "fell": outcome.fell,
        "end": outcome.state,
        "speed": (outcome.state[0] - initial[0]) / (steps * env.dt),
    }
    if env.key == "pointmass":
        result.update(closest=closest, in_target=hits / steps, crossed=crossed)
    return result


def direction(env, actor, trial, labels, anchor, t, u, stats, seed):
    """Change one response, preserving actual observation, position and remaining time."""
    rng = np.random.default_rng(seed)
    trace = actor.trace(trial["obs"][t])
    baseline = trial["action"][t]
    donor = trial["action"][u]
    np.testing.assert_array_equal(trace.action, baseline)
    records = []
    cache = {}
    for arm in labels:
        requested = realized = 0.0
        held = None
        outside = False
        if arm.name == "original":
            raw, action = trace.raw, trace.action
        else:
            layer = arm.layer
            source = trial[f"h{layer}"]
            config = stats[layer]
            changed, requested = edit(arm, source[t], source[u], config["mean"], rng)
            raw, action = actor.resume(layer, changed)
            realized = float(np.linalg.norm(changed.astype(float) - source[t]))
            outside = bool(np.any((changed < config["low"]) | (changed > config["high"])))
            if arm.name == "sham":
                np.testing.assert_array_equal(action, baseline)
                np.testing.assert_array_equal(raw, trace.raw)
            if arm.name == "whole":
                np.testing.assert_array_equal(action, donor)
                np.testing.assert_array_equal(raw, trial["raw"][u])
            if arm.name.startswith("held_"):
                held = (layer, arm.unit, changed[arm.unit])
        # Exact identical commands have identical continuations under this
        # deterministic policy. Always execute the sham independently.
        cache_key = (action.tobytes(), arm.long)
        if arm.name == "sham" or held is not None or cache_key not in cache:
            result = _follow(env, actor, anchor, action, arm.long, held)
            if held is None:
                cache[cache_key] = result
        else:
            result = cache[cache_key]
        if arm.name in ("original", "sham"):
            np.testing.assert_array_equal(result["commands"], trial["action"][t : t + 5])
            np.testing.assert_array_equal(result["trajectory"], trial["state"][t : t + 6])
            if arm.long:
                np.testing.assert_array_equal(result["end"], trial["state"][-1])
                if result["steps"] != len(trial["action"]) - t:
                    raise ValueError("Unmodified suffix ended at a different time")
        records.append(
            {
                **result,
                "raw": raw,
                "action": action,
                "requested": requested,
                "realized": realized,
                "outside": outside,
            }
        )
    arrays = {name: np.asarray([row[name] for row in records]) for name in records[0]}
    arrays["projection"] = projection(baseline, donor, arrays["action"])
    return arrays


def both(env, actor, trial, labels, steps, stats, seeds):
    """Save actions, five-decision physical outcomes and longer responses for both directions."""
    anchors = checkpoints(env, trial, steps)
    rows = [
        direction(env, actor, trial, labels, anchors[i], steps[i], steps[1 - i], stats, seeds[i])
        for i in (0, 1)
    ]
    data = {name: np.stack([r[name] for r in rows]) for name in rows[0]}
    data.update(
        {k: np.asarray(col) for k, col in zip(Arm._fields, zip(*labels, strict=True), strict=True)}
    )
    data["arm"] = data.pop("name")
    return data
