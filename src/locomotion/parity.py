"""Check the Ant adapter against Farama's wrapper and SB3's actual policy.predict.

No optimizer or cloudpickled configuration is used. See reports/amendment-01.md.
"""

import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from .checkpoint import POLICY_SHA256, SOURCE_REVISION, fetch_checkpoint
from .runtime import COUNT, log, save_json, save_npz, seed

TOLERANCE = 1e-6
WRAPPER = "119ad63879514451a2e98265453597ffd21bd6e8c8da03a47a21640be894ac14"
HERE = Path("artifacts/reference")
OUT = Path("results/reference")


def error_summary(delta):
    """Report maximum error and count failed actions, not correlated motors."""
    err = np.abs(delta)
    if not np.isfinite(err).all():
        raise ValueError("Nonfinite motor value")
    return dict(
        decisions=len(err),
        motor_values=err.size,
        max_abs=float(err.max()),
        outside=int((err.max(axis=1) > TOLERANCE).sum()),
    )


def official_policy(env, path):
    """Strictly load every saved network, then let SB3 do its own inference."""
    import torch
    from stable_baselines3.sac.policies import SACPolicy

    with ZipFile(path) as z:
        payload = z.read("policy.pth")
    if hashlib.sha256(payload).hexdigest() != POLICY_SHA256:
        raise ValueError("Unrecognized policy state")
    policy = SACPolicy(
        env.observation_space,
        env.action_space,
        lambda _: 0.0003,
        net_arch=[256] * 4,
        activation_fn=torch.nn.ReLU,
    )
    policy.load_state_dict(
        torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True), strict=True
    )
    policy.set_training_mode(False)
    return policy


def fixed_observations(policy, actor):
    """Compare every original pilot action on exactly the archived input."""
    import torch

    previous = []
    corrected = []
    hidden_errors = []
    positions = []
    layers = {}

    def capture(i):
        def hook(module, inputs, value):
            layers[i] = value.detach().numpy()[0].copy()

        return hook

    hooks = [
        module.register_forward_hook(capture(i))
        for i, module in enumerate(m for m in policy.actor.latent_pi if isinstance(m, torch.nn.ReLU))
    ]
    if len(hooks) != 4:
        raise ValueError("Unexpected SB3 activation count")
    try:
        for i in range(COUNT["pilot"]):
            with np.load(Path("results/ant/pilot/trips") / f"{i:04d}.npz") as d:
                for t, (x, y) in enumerate(zip(d["obs"], d["action"])):
                    reference = policy.predict(x, deterministic=True)[0]
                    ours, h, _ = actor.forward(x)
                    previous.append(y - reference)
                    corrected.append(ours - reference)
                    hidden_errors.append(np.max(np.abs(h - np.stack([layers[j] for j in range(4)]))))
                    positions.append((i, t))
    finally:
        for hook in hooks:
            hook.remove()
    save_npz(
        OUT / "fixed.npz",
        start_step=positions,
        numpy_delta=previous,
        pytorch_delta=corrected,
        max_hidden_delta=hidden_errors,
    )
    return {
        "original": error_summary(np.asarray(previous)),
        "corrected": error_summary(np.asarray(corrected)),
        "hidden_max_abs": float(max(hidden_errors)),
    }


def replay_branch(actor, env, x):
    """Restore a moving state and demand identical repeated transitions with a no-op patch."""
    snapshot = env.snapshot()

    def trace(obs, patch):
        rows = []
        for _ in range(5):
            action = actor.forward(obs, patch=patch)[0]
            obs, reward, info = env.step(action)
            rows.append(np.r_[obs, env.xy, action, reward, info["contacts"], info["hit"]])
            if info["hit"]:
                break
        return np.stack(rows)

    baseline = trace(x, None)
    sham = trace(env.restore(snapshot), (2, lambda h: h.copy()))
    np.testing.assert_array_equal(sham, baseline)
    env.restore(snapshot)


def compare_trip(source, env, policy, actor, index, split):
    """Step the two closed loops independently, including Farama's automatic goal change."""
    b = seed("pilot", index, 0)
    g = seed("pilot", index, 1) if split else b
    obs, _ = source.reset(seed=g)
    if split:
        # Keep the goal stream and change only the body seed to match the study protocol.
        body, _ = source.ant_env.reset(seed=b)
        obs, _ = source._get_obs(body)
    x = env.reset(b, g)
    np.testing.assert_array_equal(source.goal, env.goal)
    np.testing.assert_array_equal(x, obs)
    goal = source.goal.copy()
    hit = bool(np.linalg.norm(x[-2:]) <= 0.20)
    errors = []
    step = 0
    branch = False
    change = False
    total = 0.0
    while not hit and step < 1000:
        if step == 1:
            replay_branch(actor, env, x)
            branch = True
        expected = policy.predict(obs, deterministic=True)[0]
        action = actor.forward(x)[0]
        errors.append(float(np.max(np.abs(action - expected))))
        np.testing.assert_allclose(action, expected, rtol=0, atol=TOLERANCE)
        obs, reward, terminated, truncated, up = source.step(expected)
        x, actual, info = env.step(action)
        np.testing.assert_array_equal(env.env.data.qpos, source.ant_env.data.qpos)
        np.testing.assert_array_equal(env.env.data.qvel, source.ant_env.data.qvel)
        np.testing.assert_array_equal(obs[:-2], x[:-2])
        np.testing.assert_equal(actual, reward)
        for key in ("x_velocity", "y_velocity", "reward_survive", "reward_ctrl"):
            np.testing.assert_equal(up[key], info[key])
        np.testing.assert_array_equal(x[-2:], goal - env.xy)
        hit = source._within_goal_threshold(source.ant_env.data.qpos[:2], goal)
        change = not np.array_equal(source.goal, goal)
        if hit != info["hit"] or hit != change or terminated or truncated:
            raise AssertionError("First-arrival or continuing-task mismatch")
        if not hit:
            np.testing.assert_array_equal(obs, x)
        else:
            np.testing.assert_array_equal(obs[-2:], source.goal - env.xy)
            np.testing.assert_array_equal(env.goal, goal)
        step += 1
        total += actual
    return dict(
        id=index,
        body_seed=b,
        goal_seed=g,
        steps=step,
        first_hit=hit,
        goal_replaced=change,
        branch=branch,
        return_sum=total,
        max_abs=max(errors, default=0.0),
    )


def run():
    """Import the optional upstream packages only after verifying the source wrapper."""
    import torch
    import mujoco
    from .ant import Actor, Ant
    import gymnasium

    if hashlib.sha256((HERE / "reach_goal_ant.py").read_bytes()).hexdigest() != WRAPPER:
        raise ValueError("Wrong Farama wrapper, see docs/reference.md")
    # Keep Gymnasium as imported by the application unless PYTHONPATH explicitly
    # placed the reference release first. Both versions use identical Ant sources.
    sys.path[:0] = [str(HERE.resolve()), str(Path("artifacts/reference_packages").resolve())]
    import stable_baselines3
    from reach_goal_ant import GoalReachAnt

    if stable_baselines3.__version__ != "2.0.0":
        raise ValueError("Use the checkpoint SB3 version")
    torch.set_num_threads(1)
    directory = Path(os.getenv("MODEL_DIR", "artifacts/models"))
    actor = Actor.load(directory)
    with tempfile.TemporaryDirectory() as work, threadpool_limits(limits=1):
        # The unmodified Farama code puts its generated XML in the temp parent.
        prior = tempfile.tempdir
        try:
            tempfile.tempdir = work
            source = GoalReachAnt(goal_threshold=0.20, forward_reward_scale=10.0, continuing_task=True)
        finally:
            tempfile.tempdir = prior
        env = Ant()
        try:
            policy = official_policy(source, fetch_checkpoint(directory))
            fixed = fixed_observations(policy, actor)
            log(fixed)
            if fixed["corrected"]["outside"] or fixed["hidden_max_abs"] > TOLERANCE:
                raise ValueError("The fixed-observation gate failed")
            result = {
                "fixed": fixed,
                "gymnasium": gymnasium.__version__,
                "sb3": stable_baselines3.__version__,
                "torch": str(torch.__version__),
                "mujoco": mujoco.__version__,
                "wrapper": WRAPPER,
                "source_revision": SOURCE_REVISION,
                "policy": POLICY_SHA256,
                "tolerance": TOLERANCE,
            }
            for label in ("coupled", "independent"):
                rows = [
                    compare_trip(source, env, policy, actor, i, label == "independent")
                    for i in range(COUNT["pilot"])
                ]
                result[label] = rows
                log(
                    f"{label} starts={len(rows)} hits={sum(r['first_hit'] for r in rows)} "
                    f"steps={sum(r['steps'] for r in rows)} maximum={max(r['max_abs'] for r in rows)}"
                )
            save_json(OUT / f"comparison-{gymnasium.__version__}.json", result)
        finally:
            source.close()
            env.close()
