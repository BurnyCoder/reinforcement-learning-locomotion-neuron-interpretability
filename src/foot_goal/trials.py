"""Restore a warmed state, change its target and run every branch from that state."""

import json

import numpy as np

from locomotion.runtime import encode, save_npz
from posture.geometry import describe
from sustained.design import HOLD, WARM, seeds
from sustained.experiment import STATE, same, stack
from sustained.simulate import branch, state

from .design import AXES, SPLIT, arms, record, vectors


def warm(env, actor, reset, axis):
    """First four original commands. Both histories start from the same sampled body."""
    env.reset(*reset)
    obs = env.set_goal(env.xy + 9 * axis)
    actions = []
    path = [state(env)]
    for _ in range(WARM):
        u = actor.forward(obs)[0]
        obs, _, info = env.step(u)
        if info["hit"]:
            raise ValueError("Goal reached before switch")
        actions.append(u)
        path.append(state(env))
    saved = env.snapshot()
    return saved, {
        "state": np.stack(path),
        "actions": np.stack(actions),
        "goal": saved.goal,
        "integration": saved.integration,
        "torso": saved.torso_position,
        "rng": json.dumps([saved.body_rng, saved.goal_rng], default=encode, sort_keys=True),
    }


def redirect(env, point, axis):
    """Replace only the target input. Keep the cached pre-step torso and solver state."""
    before = env.restore(point)
    after = env.set_goal(env.xy + 9 * axis)
    changed = env.snapshot()
    np.testing.assert_array_equal(before[:-2], after[:-2])
    np.testing.assert_allclose(after[-2:], 9 * axis, atol=2e-14, rtol=0)
    np.testing.assert_array_equal(point.integration, changed.integration)
    np.testing.assert_array_equal(point.torso_position, changed.torso_position)
    if point.elapsed != changed.elapsed or any(
        json.dumps(a, default=encode, sort_keys=True) != json.dumps(b, default=encode, sort_keys=True)
        for a, b in [(point.body_rng, changed.body_rng), (point.goal_rng, changed.goal_rng)]
    ):
        raise ValueError("Target change altered time or generator state")
    return changed, after


def compact(trip, axis):
    """Pad poses only for averaging. Leave unissued motor commands marked by length."""
    n = len(trip["actions"])
    return {
        **describe(trip, axis),
        "qpos": np.pad(trip["state"][1:, :15], ((0, HOLD - n), (0, 0)), mode="edge"),
        "commands": np.pad(trip["actions"], ((0, HOLD - n), (0, 0))),
        "health": np.pad(trip["healthy"], (0, HOLD - n)),
        **{key: trip[key] for key in ("dose", "magnitude", "original")},
    }


def cell(actor, env, warmed, axis, stats, c, draws):
    """Within a cell the goal stays fixed. Only the hidden intervention differs."""
    point, obs = redirect(env, warmed, axis)
    start = state(env)
    i = c["index"]
    rows = {}

    def run(name, unit=i, level=c["value"], **options):
        trial = branch(
            actor, env, point, unit, level, HOLD, stats=stats if unit >= 0 else None, **options
        )
        np.testing.assert_array_equal(trial["state"][0], start)
        rows[name] = compact(trial, axis)
        return trial

    original = run("original", -1)
    same(original, run("sham", fraction=0.0))
    full = run("full")
    run("maximum", i, stats["level"][i, 2])
    for k, j in enumerate(c["peers"]):
        run(f"peer{k}", j, stats["level"][j, 3])
    for k, vec in enumerate(draws):
        run(f"random{k}", direction=vec, tape=full["dose"])
    if list(rows) != arms():
        raise ValueError("Arm order disagrees with analysis")
    return {"goal": point.goal, "obs": obs, **stack(list(rows.values()))}


def execute(index):
    """Each atomic file contains every counterfactual for one independent body."""
    path = record(index)
    signature = STATE["signature"]
    reset = seeds(SPLIT, index)
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if str(f["signature"]) != signature or not np.array_equal(f["reset"], reset):
                raise ValueError(f"Stale result {path}")
        return index
    env, actor = STATE["env"], STATE["actor"]
    draws = vectors(index)
    histories = []
    cells = []
    for axis in AXES:
        point, history = warm(env, actor, reset, axis)
        histories.append(history)
        cells.append(
            stack([cell(actor, env, point, a, STATE["stats"], STATE["chosen"], draws) for a in AXES])
        )
    np.testing.assert_array_equal(histories[0]["state"][0], histories[1]["state"][0])
    warmup = {"warm_" + k: v for k, v in stack(histories).items()}
    save_npz(
        path, signature=signature, reset=reset, vectors=draws, names=arms(), **warmup, **stack(cells)
    )
    return index
