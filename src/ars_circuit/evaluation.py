"""Evaluate feedback on the archived Gym implementation, preserving elapsed episode time."""

import numpy as np

from .model import UNIT


def run(env, policy, t, x, edit=None):
    """Continue from the simulator state. Gym separately rounds the reset observation."""
    if not 0 <= t < env.cap:
        raise ValueError("Invalid remaining budget")
    # https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py
    state = np.asarray(x, np.float32 if t else np.float64).copy()
    env.restore((t, state))
    obs = state.astype(np.float32)
    actions = np.empty(env.cap - t, np.float32)
    score = 0.0
    for i in range(len(actions)):
        actions[i] = policy.command(obs, edit)
        if not -1.0 <= actions[i] <= 1.0:
            raise ValueError("Invalid bounded command")
        step = env.step(actions[i : i + 1])
        score += float(step.reward)
        obs = step.obs
        if step.done:
            return {"steps": i + 1, "score": score, "hit": bool(step.arrived)}, actions[: i + 1]
    raise ValueError("Missing stop at the Gym horizon")


def paired(env, policy, trip, times):
    """Use the original command direction even when a replacement reverses the order."""
    result = {"projection": [], "delay": [], "suffix": []}
    traces = {}
    if not times:
        return result, traces
    if len(times) != 2 or times[0] == times[1]:
        raise ValueError("Expected two distinct decisions")
    for k, i in enumerate(times):
        j = times[1 - k]
        x = trip["state"][i]
        normal, trace = run(env, policy, i, x)
        if policy.has_unit:
            donor = policy.responses(trip["obs"][j])[UNIT]
            change = policy.command(trip["obs"][i], donor) - float(trace[0])
            held, zero = run(env, policy, i, x, 0.0)
        else:
            change = 0.0
            held, zero = normal, trace
        direction = np.sign(float(trip["action"][j, 0]) - float(trip["action"][i, 0]))
        result["projection"].append(float(direction * change))
        result["delay"].append(held["steps"] - normal["steps"])
        result["suffix"].append({"intact": normal, "held": held})
        traces[f"suffix_{k}"], traces[f"held_{k}"] = trace, zero
    return result, traces


def measure(env, policy, trip, times, *, original=False, perturb=False):
    """Keep predictions on the reference path separate from movement driven by the new commands."""
    obs = trip["obs"]
    row, actions = run(env, policy, 0, trip["state"][0])
    shared = np.fromiter((policy.command(x) for x in obs), np.float32, len(obs))
    target = trip["action"][:, 0]
    row["error"] = float(np.mean(abs(shared.astype(float) - target)) / 2.0)
    extra, traces = paired(env, policy, trip, times)
    row.update(extra)
    if original:
        if not (
            np.array_equal(shared, target)
            and np.array_equal(actions, target)
            and row["hit"] == bool(trip["arrived"][-1])
            and np.isclose(row["score"], trip["reward"].sum(), rtol=0, atol=1e-10)
        ):
            raise ValueError("Original controller changed on replay")
        for j, t in enumerate(times):
            if not np.array_equal(traces[f"suffix_{j}"], target[t:]):
                raise ValueError("Original suffix did not recover the trip")
    traces.update(shared=shared, actions=actions)
    if perturb:
        for name, dv in (("minus", -0.002), ("plus", 0.002)):
            x = trip["state"][0].copy()
            x[1] += dv
            row[name], traces[name] = run(env, policy, 0, x)
    return row, traces
