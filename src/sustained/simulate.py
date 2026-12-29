"""Run a frozen actor on the original simulator and change one hidden output after ReLU.

The same physics state is restored before each arm. Rendering is a separate
offline operation. All recorded frames include the post-command terminal pose.
"""

import numpy as np

from .design import HOLD, MASTER, WARM, WIDTH, outcome, seeds


def state(env):
    """The renderer needs all generalized coordinates and velocities, including root x and y."""
    d = env.env.data
    return np.concatenate((d.qpos, d.qvel))


def setup(actor, env, split, index):
    """Four unchanged commands precede the common branch point."""
    reset = seeds(split, index)
    env.reset(*reset)
    if not np.isclose(env.env.dt, 0.05):
        raise ValueError("Unexpected physics step")
    limit = np.pi if split == 2 else np.pi / 12
    a = np.random.default_rng([MASTER, 901, split, index, 1]).uniform(-limit, limit)
    axis = np.array([np.cos(a), np.sin(a)])
    obs = env.set_goal(env.xy + 9 * axis)
    before = [state(env)]
    warm = []
    for _ in range(WARM):
        u = actor.forward(obs)[0]
        obs, _, info = env.step(u)
        if info["hit"]:
            raise ValueError("Unexpected arrival before branching")
        warm.append(u)
        before.append(state(env))
    return env.snapshot(), {
        "reset": np.array(reset),
        "axis": axis,
        "goal": env.goal.copy(),
        "warm": np.stack(before),
        "warm_actions": np.stack(warm),
    }


def intervention(h, unit, level, fraction, direction, amount):
    """Match the full treatment's signed change on the random arm, even if its own body diverges."""
    x = h.copy()
    if direction is not None:
        x += amount * direction
    elif fraction == 1:
        x[unit] = level
    elif fraction:
        x[unit] = float(x[unit]) + fraction * (level - float(x[unit]))
    return x


def branch(
    actor,
    env,
    snapshot,
    index,
    level,
    steps,
    *,
    fraction=1.0,
    duration=HOLD,
    direction=None,
    tape=None,
    stats=None,
):
    """Record the realized dose, command, pose and health without extending a completed trip."""
    layer, unit = divmod(index, WIDTH)
    obs = env.restore(snapshot)
    path = [state(env)]
    actions = []
    health = []
    dose = np.zeros(HOLD)
    magnitude = np.zeros(HOLD)
    outside = np.zeros(HOLD, bool)
    original = np.zeros(HOLD, np.float32)
    if stats is not None:
        s = slice(layer * WIDTH, (layer + 1) * WIDTH)
        lo, hi = stats["low"][s], stats["high"][s]

    def change(h):
        original[t] = h[unit]
        amount = tape[t] if direction is not None else None
        x = intervention(h, unit, level, fraction, direction, amount)
        delta = x.astype(float) - h
        dose[t] = delta[unit] if direction is None else amount
        magnitude[t] = np.linalg.norm(delta)
        if stats is not None:
            outside[t] = np.any((x < lo) | (x > hi))
        return x

    for t in range(steps):
        patch = (layer, change) if index >= 0 and t < duration else None
        u = actor.forward(obs, patch=patch)[0]
        actions.append(u)
        obs, _, info = env.step(u)
        path.append(state(env))
        health.append(info["healthy"])
        if info["hit"]:
            break
    if not np.allclose(magnitude, abs(dose), atol=5e-6, rtol=3e-6):
        raise ValueError("Edit norm disagrees with requested dose")
    return {
        "state": np.stack(path),
        "actions": np.stack(actions),
        "hit": bool(info["hit"]),
        "healthy": np.array(health),
        "dose": dose,
        "magnitude": magnitude,
        "outside": outside,
        "original": original,
    }


def summarize(trip, axis, goal):
    """Keep motion during the hold distinct from recovery after release."""
    path = trip["state"]
    stop = min(HOLD, len(path) - 1)
    at = outcome(path[: stop + 1], axis)
    return {
        "pose": at[:3],
        "stable": bool(at[3] and trip["healthy"][:stop].all()),
        "health_faults": int((~trip["healthy"]).sum()),
        "end": path[-1, :3],
        "xy": path[stop, :2],
        "steps": len(path) - 1,
        "arrival": trip["hit"],
        "at_distance": np.linalg.norm(path[stop, :2] - goal),
        "distance": np.linalg.norm(path[-1, :2] - goal),
        "outside": trip["outside"][:stop].mean(),
        "rms": np.sqrt((trip["magnitude"][:stop] ** 2).mean()),
    }
