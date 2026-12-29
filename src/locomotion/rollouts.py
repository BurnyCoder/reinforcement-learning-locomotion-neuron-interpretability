"""Natural, independently seeded trials and paired competence controls.

The goal is fixed until first hit, even though Farama supplies a new goal
on the same step. See reports/preregistration.md and the linked source.
"""

import time

import numpy as np
from threadpoolctl import threadpool_limits

from .freeze import fingerprint
from .runtime import COUNT, log, read, save_json, save_npz, seed

ARMS = ("actor", "zero", "random", "shuffled")
FEATURES = ("contacts", "goal_reward", "reward_ctrl", "reward_survive", "healthy", "distance")


def sample_index(actions):
    """One initial observation for time-zero hits. Otherwise sample pre-action frames."""
    return np.linspace(0, max(0, actions - 1), max(1, min(32, actions))).round().astype(int)


def summarize(data):
    """Resample starts, never frames. Keep cloned policy/control starts aligned."""
    d = np.subtract(np.asarray(data["actor"], float), data["shuffled"])
    sampled = np.random.default_rng(20261229).choice(d, size=(10000, len(d))).mean(axis=1)
    ci = np.quantile(sampled, [0.025, 0.975])
    return {
        "success": {k: float(np.mean(v)) for k, v in data.items()},
        "gain": float(d.mean()),
        "ci": ci.tolist(),
    }


def episode(actor, env, split, i, arm, alternative, trace=False):
    """Score the original goal even when the policy receives the wrong one."""
    obs = env.reset(seed(split, i, 0), seed(split, i, 1))
    goal = env.goal.copy()
    start = float(np.linalg.norm(goal - env.xy))
    random = np.random.default_rng(seed(split, i, 2))
    snapshots = []
    rewards = []
    distance = start
    unhealthy = False
    while len(rewards) < 1000 and distance > 0.20:
        shown = obs.copy()
        if arm == "shuffled":
            shown[-2:] = alternative - env.xy
        if arm == "zero":
            action = np.zeros(8, np.float32)
        elif arm == "random":
            action = random.uniform(-1, 1, 8).astype(np.float32)
        else:
            action, h, mu = actor.forward(shown)
        xy = env.xy.copy()
        prev = obs.copy()
        obs, reward, info = env.step(action)
        distance = float(np.linalg.norm(goal - env.xy))
        rewards.append(reward)
        unhealthy |= not info["healthy"]
        if trace:
            snapshots.append((prev, xy, h, mu, action, [info[k] for k in FEATURES]))
    summary = {
        "hit": distance <= 0.20,
        "steps": len(rewards),
        "unhealthy": bool(unhealthy),
        "start_distance": start,
        "end_distance": distance,
        "progress": start - distance,
        "return": float(sum(rewards)),
    }
    if not trace:
        return summary, None
    if snapshots:
        obs, xy, h, mu, action, physics = map(np.asarray, zip(*snapshots))
    else:
        _, h, mu = actor.forward(obs)
        obs, xy, h, mu = obs[None], env.xy[None], h[None], mu[None]
        action = np.empty((0, 8))
        physics = np.empty((0, len(FEATURES)))
    return summary, dict(
        obs=obs,
        xy=xy,
        goal=goal,
        h=h,
        mu=mu,
        action=action,
        physics=physics,
        features=FEATURES,
        reward=np.asarray(rewards),
        final_xy=env.xy.copy(),
        start=np.full(len(h), i, dtype=np.int32),
    )


def replay(actor, env):
    """Verify that restoring mechanics and changing the identity hook do nothing."""
    x = env.reset(seed("pilot", 0), seed("pilot", 0, 1))
    snap = env.snapshot()
    a, _, _ = actor.forward(x)
    ref = actor.reference(x)
    np.testing.assert_allclose(a, ref, rtol=0, atol=1e-6)
    first = env.step(a)[0]
    restored = env.restore(snap)
    np.testing.assert_array_equal(restored, x)
    np.testing.assert_array_equal(
        env.step(actor.forward(restored, patch=(1, lambda h: h))[0])[0], first
    )
    return float(np.max(np.abs(a - ref)))


def _records(root, split, n):
    """Aggregate only completed rows, keeping full aligned raw traces on disk."""
    for i in range(n):
        with np.load(root / split / "trips" / f"{i:04d}.npz") as d:
            ix = sample_index(len(d["action"]))
            yield {k: d[k][ix] for k in ("obs", "h", "start")}


@threadpool_limits.wrap(limits=1)
def collect(actor, env, root, split, limit=None):
    """First run the actor across starts. Keep alternative goals independent of bodies."""
    folder = root / split
    binding = folder / "inputs.json"
    from pathlib import Path

    from . import ant, checkpoint, runtime

    pins = {
        Path(p).name: fingerprint(Path(p))
        for p in (ant.__file__, checkpoint.__file__, runtime.__file__, __file__)
    }
    if binding.exists() and read(binding) != pins:
        raise ValueError("Rollout inputs changed. Preserve this run and use a new output directory.")
    save_json(binding, pins)
    directory = folder / "trips"
    total = COUNT[split]
    n = total if limit is None else min(limit, total)
    if n < 1:
        raise ValueError("positive count required")
    t0 = time.monotonic()
    ref_error = replay(actor, env)
    # A cyclic derangement of the original goal list always uses a different draw.
    rng = np.random.default_rng(seed(split, 0, 9))
    order = rng.permutation(total)
    donors = dict(zip(order, np.roll(order, 1)))
    controls = ARMS if split in ("pilot", "test") else ARMS[:1]
    summaries = {}
    for arm in controls:
        rows = []
        for i in range(n):
            key = directory / f"{i:04d}-{arm}.json"
            raw = directory / f"{i:04d}.npz"
            if key.exists() and (arm != "actor" or raw.exists()):
                row = read(key)
                if (row["arm"], row["start_id"], row["body_seed"], row["goal_seed"]) != (
                    arm,
                    i,
                    seed(split, i),
                    seed(split, i, 1),
                ):
                    raise ValueError("Resume record belongs to another start")
                if arm == "actor" and fingerprint(raw) != row["trace_digest"]:
                    raise ValueError("Trace changed after completion")
            else:
                alt = None
                if arm == "shuffled":
                    j = int(donors[i])
                    env.reset(seed(split, j), seed(split, j, 1))
                    alt = env.goal.copy()
                row, record = episode(actor, env, split, i, arm, alt, trace=arm == "actor")
                if record is not None:
                    save_npz(raw, **record)
                    row["trace_digest"] = fingerprint(raw)
                row.update(
                    arm=arm,
                    start_id=i,
                    body_seed=seed(split, i),
                    goal_seed=seed(split, i, 1),
                    donor=int(donors[i]) if arm == "shuffled" else None,
                )
                save_json(key, row)
            rows.append(row)
            if (i + 1) % 8 == 0 or i + 1 == n:
                update = {
                    "split": split,
                    "arm": arm,
                    "done": i + 1,
                    "planned": total,
                    "elapsed": time.monotonic() - t0,
                }
                save_json(root / "status.json", update)
                log(f"{split} {arm} {i + 1}/{total}")
        summaries[arm] = rows
    parts = list(_records(root, split, n))
    save_npz(folder / "sample.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    summary = {
        "split": split,
        "starts": n,
        "complete": n == total,
        "max_action_error": ref_error,
        "sample_digest": fingerprint(folder / "sample.npz"),
        "elapsed": time.monotonic() - t0,
        "time_zero": sum(r["steps"] == 0 for r in summaries["actor"]),
        "metrics": {
            a: {k: np.mean([r[k] for r in rows]) for k in ("steps", "unhealthy", "progress", "return")}
            for a, rows in summaries.items()
        },
    }
    if len(controls) > 1:
        summary.update(summarize({a: [r["hit"] for r in rows] for a, rows in summaries.items()}))
        summary["competent"] = split == "test" and n == total and summary["ci"][0] > 0
    save_json(folder / "summary.json", summary)
    log(summary)
    return summary
