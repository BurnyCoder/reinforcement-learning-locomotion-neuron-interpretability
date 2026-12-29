"""Additional duration-matched MountainCar comparisons after the original ARS evaluation."""

from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_npz

ROOT = Path("results/car-hold")
BASE = Path("results/transfer/car-ars")
N_CONTROL = 8
NAMES = ("original", "held", "peer", "random")


def vector(width, index, recipient, draw):
    """The same direction applies at all steps on a branch, with a different seed for each draw."""
    v = np.random.default_rng([20261229, 951, index, recipient, draw]).standard_normal(width)
    return v / np.linalg.norm(v)


def change(hidden, unit, axis, amount):
    """Clamp the chosen unit, or add the signed dose of the corresponding matched hold."""
    h = hidden.copy()
    if axis is None:
        amount = -float(h[unit])
        h[unit] = 0
    else:
        h += amount * axis
    return h, amount


def median_location(delay):
    """Select from both directions without using any random outcome. Rows must be in reset order."""
    a = np.asarray(delay)
    return tuple(map(int, np.unravel_index(np.argmin(abs(a - np.median(a))), a.shape)))


def groups(rows):
    """Average directions separately within each start before pooling starts."""
    if rows.ndim != 3 or rows.shape[1:] != (2, 2 + 2 * N_CONTROL):
        raise ValueError("Missing or repeated arms")
    a = rows.mean(1)
    return dict(zip(NAMES, [a[:, 0], a[:, 1], a[:, 2:10].mean(1), a[:, 10:].mean(1)], strict=True))


def contrasts(steps):
    """Paired uncertainty uses whole starting states rather than individual commands."""
    g = groups(steps)
    x = np.random.default_rng([20261229, 952]).integers(len(steps), size=(10000, len(steps)))
    out = {}
    for name, y in g.items():
        if name == "held":
            continue
        d = g["held"] - y
        out[name] = {
            "mean": float(d.mean()),
            "median": float(np.median(d)),
            "positive": float((d > 0).mean()),
            "ci": np.quantile(d[x].mean(1), [0.025, 0.975]).tolist(),
        }
    return out


def rollout(env, actor, anchor, limits, unit=None, axis=None, tape=None):
    """Replay through arrival or the original cap using the real Gym state and feedback."""
    env.restore(anchor)
    states = [env.state()]
    actions, doses, outside, hidden, norms = [], [], [], [], []
    while env.t < env.cap:
        trace = actor.trace(states[-1])
        h = trace.hidden[0]
        if unit is None:
            action = trace.action
            edited, amount = h, 0.0
        else:
            t = len(actions)
            dose = tape[t] if tape is not None and t < len(tape) else 0.0
            edited, amount = change(h, unit, axis, dose)
            action = actor.resume(0, edited)[1]
        norms.append(np.linalg.norm(edited.astype(float) - h))
        outside.append(np.any((edited < limits[0]) | (edited > limits[1])))
        hidden.append(h)
        actions.append(action.copy())
        doses.append(amount)
        step = env.step(action)
        states.append(step.state)
        if step.done:
            break
    np.testing.assert_allclose(norms, np.abs(doses), rtol=3e-6, atol=5e-6)
    return {
        "state": np.stack(states),
        "action": np.stack(actions),
        "dose": np.array(doses),
        "hit": bool(step.arrived),
        "outside": np.array(outside),
        "h": np.stack(hidden),
        "error": float(np.max(abs(np.asarray(norms) - np.abs(doses)))),
    }


def check_baseline(old, recipient, key, path):
    """Match the prior edit file at every saved early step and at the final decision."""
    k = np.flatnonzero(old["arm"] == key).item()
    np.testing.assert_array_equal(path["action"][:5], old["commands"][recipient, k])
    np.testing.assert_array_equal(path["state"][:6], old["trajectory"][recipient, k])
    np.testing.assert_array_equal(path["state"][-1], old["end"][recipient, k])
    np.testing.assert_equal(path["hit"], old["hit"][recipient, k])
    np.testing.assert_equal(len(path["action"]), old["steps"][recipient, k])


def source(index):
    """Validate the pre-existing paired observations before reproducing a branch."""
    folder = BASE / "edits/test"
    p = folder / f"start_{index:03d}.npz"
    if fingerprint(p) != read(folder / "summary.json")["files"][p.name]:
        raise ValueError("Changed original intervention archive")
    with np.load(p) as f:
        return dict(f)


def run_one(env, actor, config, index, phase):
    """The replay phase covers both unedited and treated trajectories before adding controls."""
    old = source(index)
    if not old["matched"]:
        return None
    unit, peers = config["unit"], config["peers"]
    limits = config["limits"]
    replay = ROOT / "replay" / f"{index:03d}.npz"
    result = {}
    if phase == "replay":
        for j, t in enumerate(old["times"]):
            anchor = (int(t), old["obs"][j].copy())
            for name, key in [("original", None), ("held_zero", unit)]:
                path = rollout(env, actor, anchor, limits, key)
                check_baseline(old, j, name, path)
                result.update({f"{j}_{name}_{k}": v for k, v in path.items()})
        target = replay
    else:
        if fingerprint(replay) != config["hashes"][replay.name]:
            raise ValueError("Changed unedited or held replay")
        with np.load(replay) as f:
            saved = dict(f)
        summaries = []
        for j, t in enumerate(old["times"]):
            anchor = (int(t), old["obs"][j].copy())
            paths = [
                {k: saved[f"{j}_{name}_{k}"] for k in ("action", "hit", "outside", "error", "dose")}
                for name in ("original", "held_zero")
            ]
            for peer in peers:
                paths.append(rollout(env, actor, anchor, limits, peer))
            for draw in range(N_CONTROL):
                v = vector(len(limits[0]), index, j, draw)
                p = rollout(env, actor, anchor, limits, unit, v, paths[1]["dose"])
                paths.append(p)
                if draw == 0:
                    result.update({f"{j}_random_{k}": value for k, value in p.items()})
            summaries.append(
                [[len(p["action"]), p["hit"], np.mean(p["outside"]), p["error"]] for p in paths]
            )
        result["arms"] = np.asarray(summaries)
        target = ROOT / "controls" / replay.name
    save_npz(target, index=index, times=old["times"], **result)
    return target.name, fingerprint(target)
