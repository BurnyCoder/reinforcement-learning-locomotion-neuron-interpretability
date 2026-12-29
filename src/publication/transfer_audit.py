"""Offline accounting for fixed controllers. Read the stored arrays without policy code.

The simulator-specific checks follow the original equations linked in docs/transfer.md.
This does not re-simulate the rigid body or infer actions from weights.
"""

import hashlib
import math

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import COUNT, read


def action_error(key, raw, action):
    """Check tanh or clipping with NumPy in float64, including saturated commands."""
    if (
        raw.shape != action.shape
        or not raw.size
        or not np.isfinite(raw).all()
        or not np.all(abs(action) <= 1)
    ):
        raise AssertionError("Invalid motor data")
    expected = np.tanh(raw.astype(float)) if key in ("car-ars", "pointmass") else np.clip(raw, -1, 1)
    np.testing.assert_allclose(action, expected, rtol=0, atol=1e-6)
    return float(np.max(abs(expected - action)))


def audit_car(trial):
    """Rebuild the transitions, effort cost and pre-rounding goal from each logged state.

    https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121
    """
    state = trial["state"]
    np.testing.assert_array_equal(state[:-1].astype(np.float32), trial["obs"])
    np.testing.assert_array_equal(state[-1].astype(np.float32), trial["final_obs"])
    hit = car_motion(state, trial["action"])
    np.testing.assert_array_equal(trial["arrived"], np.r_[False, hit])
    u = trial["action"][:, 0].astype(float)
    np.testing.assert_allclose(trial["reward"], 100 * hit - 0.1 * u**2, rtol=0, atol=1e-12)


def car_motion(state, actions):
    """Reconstruct full or suffix transitions with the Gym equations linked above."""
    x, v = state[:-1].astype(float).T
    u = actions[:, 0].astype(float)
    force = np.clip(u, -1, 1)
    velocity = np.clip(v + (0.0015 * force - 0.0025 * np.cos(3 * x)), -0.07, 0.07)
    position = np.clip(x + velocity, -1.2, 0.6)
    velocity[(position == -1.2) & (velocity < 0)] = 0
    hit = (position >= 0.45) & (velocity >= 0)
    np.testing.assert_array_equal(state[1:], np.column_stack([position, velocity]).astype(np.float32))
    if hit[:-1].any():
        raise AssertionError("Car continued after arrival")
    return hit


def audit_point(trial, row):
    """Rebuild the observation, entry and *post-action* reward from physics state.

    https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py#L99-L115
    https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml#L21-L28
    https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/utils/rewards.py#L45-L76
    """
    state = trial["state"]
    np.testing.assert_array_equal(state[:-1].astype(np.float32), trial["obs"])
    np.testing.assert_array_equal(state[-1].astype(np.float32), trial["final_obs"])
    distance = np.hypot(state[:, 0], state[:, 1])
    radius = 0.015
    entered = distance <= radius
    np.testing.assert_array_equal(trial["arrived"], entered)
    np.testing.assert_allclose(row["in_target"], entered[1:].mean())
    np.testing.assert_allclose(row["closest"], distance.min())
    np.testing.assert_equal(row["crossed"], bool(((state[1:, :2] * state[0, :2]).sum(1) < 0).any()))
    # One margin beyond the edge earns 0.1 before control costs. The quadratic
    # cost averages over the two bounded motor commands and vanishes at zero.
    margins = np.maximum(distance[1:] - radius, 0) / radius
    proximity = np.exp(np.log(0.1) * margins**2)
    effort = np.mean(trial["action"].astype(float) ** 2, axis=1)
    np.testing.assert_allclose(trial["reward"], proximity * (1 - effort / 5), atol=1e-12, rtol=1e-12)


def audit_forward(key, trial):
    """Rebuild Gym v3 observation, termination and per-decision reward from real states.

    https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/swimmer_v3.py
    https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/hopper_v3.py
    https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/common/wrappers/time_feature.py
    """
    state, command = trial["state"], trial["action"]
    n = len(command)
    np.testing.assert_equal(int(trial["cap"]), 1000)
    if key == "swimmer":
        np.testing.assert_equal(state.shape, (n + 1, 10))
        np.testing.assert_equal(command.shape, (n, 2))
        # Five positions and five velocities. The wrapper drops both world
        # translations and appends the remaining fraction, starting at one.
        clock = 1 - np.arange(n + 1) / 1000
        obs = np.column_stack((state[:, 2:], clock)).astype(np.float32)
        fallen = np.zeros(n, bool)
        dt, living, coefficient = 0.04, 0.0, 1e-4
    elif key == "hopper":
        np.testing.assert_equal(state.shape, (n + 1, 12))
        np.testing.assert_equal(command.shape, (n, 3))
        obs = np.column_stack((state[:, 1:6], np.clip(state[:, 6:], -10, 10)))
        # Health tests the unclipped post-step state. All three intervals are open.
        after = state[1:]
        fallen = (
            (after[:, 1] <= 0.7)
            | (abs(after[:, 2]) >= 0.2)
            | (np.max(abs(after[:, 2:]), axis=1) >= 100)
        )
        # In Gym v3 terminate_when_unhealthy=True makes the bonus unconditional
        # even on the final step. Requiring it only on healthy steps is a different task.
        dt, living, coefficient = 0.008, 1.0, 1e-3
    else:
        raise ValueError(key)
    if not np.isfinite(state).all():
        raise AssertionError("Nonfinite state")
    np.testing.assert_equal(float(trial["dt"]), dt)
    np.testing.assert_array_equal(trial["obs"], obs[:-1])
    np.testing.assert_array_equal(trial["final_obs"], obs[-1])
    np.testing.assert_array_equal(trial["fell"], np.r_[False, fallen])
    # Keep float32 squaring and summation, then the scalar promotion in the Gym step.
    cost = np.sum(command**2, axis=1).astype(float) * coefficient
    reward = np.diff(state[:, 0]) / dt + living - cost
    np.testing.assert_allclose(trial["reward"], reward, rtol=1e-11, atol=1e-11)


def audit_walker(trial):
    """Reconstruct Walker reward and saved velocity channels without running Box2D.

    https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py#L401-L457
    The registry sets a separate episode cap. A hull collision overrides the
    reward even when the last displacement crosses the finish line.
    """
    state, command = trial["state"], trial["action"]
    obs = np.vstack([trial["obs"], trial["final_obs"]])
    n = len(command)
    if (trial["dt"], trial["cap"]) != (1 / 50, 1600):
        raise AssertionError("Unexpected Walker clock")
    if state.shape != (n + 1, 8) or command.shape != (n, 4) or obs.shape != (n + 1, 24):
        raise AssertionError("Unexpected Walker trajectory dimensions")
    if not all(np.isfinite(a).all() for a in (state, obs, command)):
        raise AssertionError("Nonfinite Walker record")
    if not np.isin(obs[:, [8, 13]], [0, 1]).all() or np.any((obs[:, 14:] < 0) | (obs[:, 14:] > 1)):
        raise AssertionError("Invalid contact indicator or lidar fraction")
    # The original environment computes these in Python before casting the vector to float32.
    velocity = 0.3 * state[:, 2:4].astype(float) * (np.array([600.0, 400.0]) / 30) / 50
    np.testing.assert_array_equal(obs[:, 2:4], velocity.astype(np.float32))
    x, fell = state[:, 0].astype(float), trial["fell"]
    if fell[:-1].any() or np.any((x < 0) & ~fell) or np.any(abs(command) > 1):
        raise AssertionError("Invalid fall timing or motor range")
    arrived = (x > 190 * (14 / 30)) & ~fell
    np.testing.assert_array_equal(trial["arrived"], arrived)
    if arrived[:-1].any():
        raise AssertionError("Walker continued after arrival")
    # Reset already took an internal zero-action step. Its shaping is the first reference.
    shaping = 130 * x / 30 - 5 * np.abs(obs[:, 0].astype(float))
    cost = 0.00035 * 80 * np.abs(command.astype(float)).sum(axis=1)
    reward = np.where(fell[1:], -100.0, np.diff(shaping) - cost)
    np.testing.assert_allclose(trial["reward"], reward, rtol=1e-11, atol=1e-11)


def audit_outcome(key, trial, row):
    """Recompute first entry, stop, speed and return using all original steps."""
    s = trial["state"]
    n = len(trial["action"])
    if n + 1 != len(s) or n != len(trial["reward"]) or not 1 <= n <= int(trial["cap"]):
        raise AssertionError("Unexpected trajectory length")
    goal = trial["arrived"]
    fall = trial["fell"]
    if goal.shape != (n + 1,) or fall.shape != (n + 1,) or fall[:-1].any():
        raise AssertionError("Invalid termination sequence")
    if key.startswith("car-"):
        audit_car(trial)
    elif key == "pointmass":
        audit_point(trial, row)
    elif key == "walker":
        audit_walker(trial)
    elif key in ("swimmer", "hopper"):
        np.testing.assert_array_equal(goal, np.zeros(n + 1, bool))
        audit_forward(key, trial)
    else:
        raise ValueError(f"Unknown task {key}")
    np.testing.assert_equal(row["steps"], n)
    np.testing.assert_equal(row["first"], int(np.argmax(goal)) if goal.any() else None)
    for k, value in (("arrived", goal.any()), ("fell", fall.any()), ("cap", n == trial["cap"])):
        np.testing.assert_equal(row[k], bool(value))
    if n < trial["cap"] and not (fall[-1] or goal[-1]):
        raise AssertionError("Unexplained early end")
    speed = (s[-1, 0] - s[0, 0]) / (trial["dt"] * n)
    np.testing.assert_allclose(row["speed"], speed, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(row["return"], math.fsum(trial["reward"]), rtol=1e-11, atol=1e-9)


def audit(root, stage):
    """Verify all source digests, controls and feature/label alignment for one split."""
    path = root / stage / "summary.json"
    runs = read(path)
    key = root.name
    if key != runs["key"] or stage != runs["stage"] or not runs["complete"]:
        raise ValueError("Missing or mislabeled experiment")
    controls = stage == "controls"
    count = COUNT["pilot" if controls else stage]
    sample = {}
    if not controls:
        source = path.with_name("sample.npz")
        if fingerprint(source) != runs["sample_digest"]:
            raise ValueError("Sample changed")
        with np.load(source) as payload:
            sample = dict(payload)
    prior = {}
    for earlier in ("pilot", "discovery", "validation", "test"):
        if earlier == stage or controls:
            break
        prior.update(
            {r["seed"]: earlier for r in read(root / earlier / "summary.json")["rows"]["actor"]}
        )
    observed = set()
    decisions = hits = terminated = clipped = motors = 0
    err = 0.0
    for arm in ("zero", "random") if controls else ("actor",):
        rows = runs["rows"][arm]
        if len(rows) != count or len({row["seed"] for row in rows}) != count:
            raise ValueError("Repeated or incomplete split")
        for i, row in enumerate(rows):
            relative = f"{arm}/{i:04d}.npz"
            data = root / stage / relative
            if runs["files"][relative] != fingerprint(data) or row["seed"] in prior:
                raise ValueError(f"Changed evidence or overlapping reset at {relative}")
            with np.load(data, allow_pickle=False) as f:
                trial = dict(f)
            if (
                int(trial["index"]) != i
                or int(trial["seed"]) != row["seed"]
                or str(trial["arm"]) != arm
            ):
                raise ValueError("Mismatched trip")
            observed.add(row["seed"])
            audit_outcome(key, trial, row)
            a = trial["action"]
            decisions += len(a)
            hits += int(row["arrived"])
            terminated += int(row["fell"])
            motors += a.size
            if controls:
                with np.load(root / "pilot" / f"actor/{i:04d}.npz") as baseline:
                    np.testing.assert_equal(int(baseline["seed"]), row["seed"])
                    np.testing.assert_array_equal(baseline["state"][0], trial["state"][0])
                if arm == "zero":
                    np.testing.assert_array_equal(a, np.zeros_like(a))
                elif not np.all(abs(a) <= 1):
                    raise AssertionError("Random motor value out of bounds")
            else:
                err = max(err, action_error(key, trial["raw"], a))
                clipped += int((abs(a) == 1).sum())
                ix = sample["start"] == i
                frames = np.rint(np.linspace(0, len(a) - 1, min(len(a), 32))).astype(int)
                np.testing.assert_array_equal(sample["frame"][ix], frames)
                for field in sample.keys() - {"start", "frame"}:
                    np.testing.assert_array_equal(sample[field][ix], trial[field][frames])
        metric = runs["summary"][arm]
        for name in ("arrived", "fell", "cap"):
            np.testing.assert_equal(sum(r[name] for r in rows), metric[name])
        for name in ("return", "steps", "speed"):
            np.testing.assert_allclose(
                math.fsum(r[name] for r in rows) / count, metric[name]["mean"], atol=1e-10
            )
    if len(observed) != count:
        raise ValueError("Unpaired control starts")
    return {
        "key": key,
        "stage": stage,
        "verified": True,
        "starts": count,
        "decisions": decisions,
        "motors": motors,
        "arrivals": hits,
        "falls": terminated,
        "bounded_max_error": None if controls else err,
        "exact_limit_fraction": None if controls else clipped / motors,
        "summary_sha256_lf": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }
