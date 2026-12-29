"""Per-step evidence for qualification and natural transfer trips.

The final physical state is retained but excluded from the input sample.
Reference comparisons precede the zero-action and uniform-action controls.
"""

import numpy as np

from locomotion.rollouts import sample_index

from .actor import stream
from .reference import Comparison


def subsample(length):
    """Apply the Ant cap and common frame spacing, with no synthetic end action."""
    if length <= 0:
        raise ValueError("Transfer trials require an observation before an action")
    return sample_index(length)


def collect(env, actor, split, index, arm, reference=None):
    """Execute a complete trip. Keep full temporal resolution and the physical state at reset."""
    if (arm != "actor" and split != "pilot") or arm not in ("actor", "random", "zero"):
        raise ValueError("Controls belong only to the transfer pilot")
    if reference is not None and (arm != "actor" or split != "pilot"):
        raise ValueError("The reference is used only in the initial intact pilot")
    key = env.key
    seed = stream(key, split, index)
    obs = env.reset(seed)
    uniform = np.random.default_rng(stream(key, split, index, 1))
    start = env.state()
    arrived = bool(key == "pointmass" and np.linalg.norm(start[:2]) <= env.radius)
    trial = {
        "state": [start],
        "obs": [],
        "action": [],
        "reward": [],
        "arrived": [arrived],
        "fell": [False],
    }
    if arm == "actor":
        trial.update(scaled=[], raw=[], **{f"h{i}": [] for i in range(len(actor.widths))})
    check = Comparison()
    while True:
        trial["obs"].append(obs.copy())
        if arm == "actor":
            data = actor.trace(obs)
            action = data.action
            if reference is not None:
                check.observe(data, reference.trace(obs))
            trial["scaled"].append(data.scaled)
            trial["raw"].append(data.raw)
            for i, h in enumerate(data.hidden):
                trial[f"h{i}"].append(h)
                if reference is not None:
                    # An insertion with the same value must reproduce the decision.
                    a, b = actor.resume(i, h)
                    if not np.array_equal(a, data.raw) or not np.array_equal(b, action):
                        raise ValueError("Resuming with an identical hidden state changed a decision")
        elif arm == "random":
            action = uniform.uniform(-1, 1, env.motors).astype(np.float32)
        else:
            action = np.zeros(env.motors, dtype=np.float32)
        if action.shape != (env.motors,) or not np.all(np.abs(action) <= 1):
            raise ValueError("Invalid motor command")
        step = env.step(action)
        trial["state"].append(step.state)
        trial["action"].append(action)
        trial["arrived"].append(step.arrived)
        trial["fell"].append(step.fell)
        trial["reward"].append(step.reward)
        obs = step.obs
        if step.done:
            break
        if len(trial["action"]) >= env.cap:
            raise RuntimeError("The environment failed to stop at the registered cap")
    arrays = {name: np.asarray(values) for name, values in trial.items()}
    if not all(np.isfinite(val).all() for val in arrays.values()):
        raise ValueError("Nonfinite trial")
    arrays.update(seed=seed, index=index, dt=env.dt, final_obs=obs, cap=env.cap)
    if reference is not None:
        replay(env, arrays)
        arrays.update({f"ref_{name}": v for name, v in check.summary().items()})
    return arrays


def replay(env, trial):
    """A full open-loop check requires the same states, observed inputs, rewards and stops."""
    first = env.reset(int(trial["seed"]))
    if not (np.array_equal(first, trial["obs"][0]) and np.array_equal(env.state(), trial["state"][0])):
        raise ValueError("Initial simulator state changed")
    n = len(trial["action"])
    for t, command in enumerate(trial["action"], 1):
        output = env.step(command)
        expected = trial["obs"][t] if t < n else trial["final_obs"]
        if not (
            np.array_equal(output.state, trial["state"][t])
            and np.array_equal(output.obs, expected)
            and output.arrived == trial["arrived"][t]
            and output.fell == trial["fell"][t]
            and output.reward == trial["reward"][t - 1]
            and output.done == (t == n)
        ):
            raise ValueError(f"Open-loop replay changed at step {t}")


def statistics(key, trial):
    """Count first entry including reset. Occupancy counts only post-command instants."""
    state = trial["state"]
    n = len(trial["action"])
    times = np.flatnonzero(trial["arrived"])
    row = {
        "seed": int(trial["seed"]),
        "steps": n,
        "return": float(trial["reward"].sum()),
        "arrived": bool(len(times)),
        "first": int(times[0]) if len(times) else None,
        "fell": bool(trial["fell"].any()),
        "cap": bool(n == trial["cap"]),
        "speed": float((state[-1, 0] - state[0, 0]) / (trial["dt"] * n)),
    }
    if key == "pointmass":
        position = state[:, :2]
        row.update(
            closest=float(np.linalg.norm(position, axis=1).min()),
            in_target=float(trial["arrived"][1:].mean()),
            crossed=bool(np.any(position[1:] @ position[0] < 0)),
        )
    if "ref_pass" in trial:
        row["reference"] = {
            k[4:]: np.asarray(v).item() for k, v in trial.items() if k.startswith("ref_")
        }
    return row


def paired(key, difference, kind=2):
    """Common reset as resampling unit for each estimate. Report the full seed-paired contrast."""
    rng = np.random.default_rng(stream(key, "pilot", 0, kind))
    differences = np.asarray(difference, float)
    draws = rng.choice(differences, size=(10000, len(differences))).mean(1)
    return {"delta": float(differences.mean()), "ci": np.quantile(draws, [0.025, 0.975]).tolist()}


def compare_controls(key, groups):
    """Qualification uses the direction of the estimate. The interval quantifies uncertainty."""
    metric = "speed" if key in ("swimmer", "hopper") else "arrived"
    record = {"metric": metric}
    ids = [r["seed"] for r in groups["actor"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or repeated pilot seeds")
    for condition in ("zero", "random"):
        default = groups["actor"]
        control = groups[condition]
        if ids != [r["seed"] for r in control]:
            raise ValueError("Unpaired control seeds")
        diffs = [float(a[metric]) - float(b[metric]) for a, b in zip(default, control, strict=True)]
        record[condition] = paired(key, diffs)
    record["pass"] = min(record[k]["delta"] for k in ("zero", "random")) > 0
    return record
