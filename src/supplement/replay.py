"""Reproduce pilot records without invoking the data collector or any saved verdicts.

Selection, decision rules and references are in reports/reviews/independent-replay-protocol.md.
Each controller has a fresh interpreter to avoid mixing incompatible versions of SB3.
"""

import hashlib
import io
import pickletools
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from dotenv import dotenv_values

from locomotion.runtime import read, seed

LIMIT = 1e-6
MODELS = Path(dotenv_values(".env").get("MODEL_DIR", "artifacts/models"))


def discrepancy(actual, expected):
    """Compare every component in double precision, without broadcasting or NaN masking."""
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if not a.size or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"Invalid or incompatible signals {a.shape}, {b.shape}")
    return float(np.max(np.abs(a - b)))


def measure(errors, name, actual, expected):
    """Accumulate absolute differences before enforcing the motor and activation tolerance."""
    value = discrepancy(actual, expected)
    errors[name] = max(errors.get(name, 0), value)
    if value > LIMIT:
        raise ValueError(f"{name} discrepancy {value} exceeds {LIMIT}")


def exact(actual, expected):
    """Do not extend the motor tolerance to a physical state or reward."""
    if discrepancy(actual, expected):
        raise ValueError(f"Expected {expected}, observed {actual}")


def checked(path, digest):
    """Read the exact bytes named by a public record before using any arrays."""
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Mismatch in {path}")
    return payload


def trial(path, digest):
    """Load each compressed field once for the many single-step comparisons."""
    with np.load(io.BytesIO(checked(path, digest)), allow_pickle=False) as arrays:
        return dict(arrays)


def ant_trial(folder, index):
    """The corrected and retired pilot use the same seed streams and separate recordings."""
    directory = Path("results") / folder / "pilot/trips"
    row = read(directory / f"{index:04d}-actor.json")
    exact(
        [row["start_id"], row["body_seed"], row["goal_seed"]],
        [index, seed("pilot", index), seed("pilot", index, 1)],
    )
    data = trial(directory / f"{index:04d}.npz", row["trace_digest"])
    exact(len(data["action"]), row["steps"])
    return row, data


def ant_episode(index, independent, source, policy, actor, env, hooks, errors):
    """Run two closed loops with different control implementations on identical starts."""
    body = seed("pilot", index)
    target = seed("pilot", index, 1) if independent else body
    upstream = source.reset(seed=target)[0]
    if independent:
        row, data = ant_trial("ant-sb3", index)
        upstream = source._get_obs(source.ant_env.reset(seed=body)[0])[0]
        exact(source.goal, data["goal"])
    obs = env.reset(body, target)
    goal = source.goal.copy()
    exact(env.goal, goal)
    exact(obs, upstream)
    hit = np.linalg.norm(goal - env.xy) <= 0.2
    steps = 0
    total = 0.0
    unhealthy = False
    branch = []
    while not hit and steps < 1000:
        # A nontrivial snapshot exercises the MuJoCo warm start and cached torso position.
        if steps == 1:
            snapshot = env.snapshot()
            x = obs
            for _ in range(5):
                a = actor.forward(x, patch=(0, np.copy))[0]
                x, reward, info = env.step(a)
                branch.append(np.r_[x, a, reward, env.xy, info["hit"], info["contacts"]])
                if info["hit"]:
                    break
            exact(env.restore(snapshot), obs)

        hooks.clear()
        command = policy.predict(upstream, deterministic=True)[0]
        action, hidden, mu = actor.forward(obs)
        measure(errors, "action", action, command)
        measure(errors, "hidden", hidden, np.stack(hooks[:-1]))
        measure(errors, "mean", mu, hooks[-1])
        if independent:
            exact(data["obs"][steps], obs)
            exact(data["xy"][steps], env.xy)
            for k, v in (("action", command), ("h", hidden), ("mu", mu)):
                measure(errors, f"saved_{k}", data[k][steps], v)
        upstream, reference, ended, truncated, _ = source.step(command)
        obs, reward, info = env.step(action)
        exact(reward, reference)
        exact(env.env.state_vector(), source.ant_env.state_vector())
        exact(obs[:-2], upstream[:-2])
        exact(env.goal, goal)
        exact(obs[-2:], goal - env.xy)
        hit = np.linalg.norm(goal - env.xy) <= 0.2
        # The source changes its goal at a hit. It does not terminate the underlying task.
        exact(
            [ended, truncated, info["hit"], not np.array_equal(source.goal, goal)],
            [False, False, hit, hit],
        )
        exact(upstream[-2:], source.goal - env.xy)
        if 1 <= steps <= len(branch):
            exact(branch[steps - 1], np.r_[obs, action, reward, env.xy, hit, info["contacts"]])
        if independent:
            exact(data["reward"][steps], reward)
            exact(data["physics"][steps], [info[k] for k in data["features"]])
        total += reward
        unhealthy |= not info["healthy"]
        steps += 1
    swaps = 0
    if independent:
        exact(
            [steps, hit, total, unhealthy], [row["steps"], row["hit"], row["return"], row["unhealthy"]]
        )
        exact(data["final_xy"], env.xy)
        if steps > 1:
            # The last recorded decision supplies the donor, the first is the recipient.
            donor = policy.predict(data["obs"][-1], deterministic=True)[0]
            for layer in range(4):
                h = data["h"][-1, layer]
                edited = actor.forward(data["obs"][0], patch=(layer, lambda _, value=h: value))[0]
                measure(errors, "full_layer", edited, donor)
                swaps += 1
    return {
        "id": index,
        "steps": steps,
        "arrived": bool(hit),
        "restored_steps": len(branch),
        "swaps": swaps,
    }


def ant():
    """Compare the archived SAC actor to the original policy and pinned training wrapper."""
    import torch

    from locomotion.ant import Actor, Ant
    from locomotion.checkpoint import ARCHIVE_NAME, ARCHIVE_SHA256

    folder = Path("artifacts/reference")
    checked(
        folder / "reach_goal_ant.py", "119ad63879514451a2e98265453597ffd21bd6e8c8da03a47a21640be894ac14"
    )
    sys.path[:0] = [str(folder.resolve()), str(Path("artifacts/reference_packages").resolve())]
    from reach_goal_ant import GoalReachAnt
    from stable_baselines3.sac.policies import SACPolicy

    # Farama writes one XML to the parent of its temporary directory. Isolate that write.
    with tempfile.TemporaryDirectory() as work:
        prior = tempfile.tempdir
        try:
            tempfile.tempdir = work
            original = GoalReachAnt(
                goal_threshold=0.20, forward_reward_scale=10.0, continuing_task=True
            )
        finally:
            tempfile.tempdir = prior
    hooks, errors, old = [], {}, []
    with closing(original), closing(Ant()) as env:
        with ZipFile(io.BytesIO(checked(MODELS / ARCHIVE_NAME, ARCHIVE_SHA256))) as archive:
            tensors = torch.load(
                io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True
            )
        actor = Actor.load(MODELS)
        # https://stable-baselines3.readthedocs.io/en/v2.0.0/_modules/stable_baselines3/sac/policies.html
        policy = SACPolicy(
            original.observation_space,
            original.action_space,
            lambda _: 0.0003,
            net_arch=[256] * 4,
            activation_fn=torch.nn.ReLU,
        )
        policy.load_state_dict(tensors, strict=True)
        policy.eval()
        if policy.device.type != "cpu" or sys.modules["stable_baselines3"].__version__ != "2.0.0":
            raise RuntimeError("Unexpected device or Ant policy library")
        for i in range(32):
            _, retired = ant_trial("ant", i)
            for t, saved in enumerate(retired["action"]):
                obs = retired["obs"][t]
                reference = policy.predict(obs, deterministic=True)[0]
                old.append(discrepancy(saved, reference))
                measure(errors, "corrected_on_retired_inputs", actor.forward(obs)[0], reference)
        layers = [m for m in policy.actor.latent_pi if isinstance(m, torch.nn.ReLU)]
        for layer in [*layers, policy.actor.mu]:
            layer.register_forward_hook(lambda _, __, y: hooks.append(y.detach().numpy()[0].copy()))
        runs = {}
        for split in ("independent", "coupled"):
            runs[split] = [
                ant_episode(i, split == "independent", original, policy, actor, env, hooks, errors)
                for i in range(32)
            ]
    return dict(
        max_abs=errors,
        retired={"steps": len(old), "max_abs": max(old), "outside": sum(d > LIMIT for d in old)},
        **runs,
    )


def transfer_episode(index, env, actor, reference, manifest, errors):
    """Run fresh policy commands and compare the resulting state history with the archive."""
    from transfer.actor import stream

    key = actor.key
    name = f"actor/{index:04d}.npz"
    path = Path("results/transfer") / key / "pilot" / name
    data = trial(path, manifest["files"][name])
    start = stream(key, "pilot", index)
    exact([data["index"], data["seed"], data["cap"], data["dt"]], [index, start, env.cap, env.dt])
    obs = env.reset(start)
    exact(env.state(), data["state"][0])
    steps = len(data["action"])
    if not 0 < steps <= env.cap:
        raise ValueError("Invalid pilot length")
    branch = []
    for t in range(steps):
        if t == 1:
            saved = env.snapshot()
            branch = [env.step(a) for a in data["action"][1:6]]
            env.restore(saved)
            exact(env.state(), data["state"][t])
        exact(obs, data["obs"][t])
        record, expected = actor.trace(obs), reference.trace(obs)
        for name in ("action", "raw", "scaled"):
            measure(errors, name, getattr(record, name), getattr(expected, name))
            measure(errors, f"saved_{name}", data[name][t], getattr(expected, name))
        for layer, (value, target) in enumerate(zip(record.hidden, expected.hidden, strict=True)):
            measure(errors, "hidden", value, target)
            measure(errors, "saved_hidden", data[f"h{layer}"][t], target)
            exact(actor.resume(layer, value)[1], record.action)
        actual = env.step(record.action)
        if 1 <= t <= len(branch):
            for a, b in zip(actual, branch[t - 1], strict=True):
                exact(a, b)
        exact(actual.state, data["state"][t + 1])
        exact(
            [actual.reward, actual.arrived, actual.fell, actual.done],
            [data["reward"][t], data["arrived"][t + 1], data["fell"][t + 1], t + 1 == steps],
        )
        # The local drivers for these two tasks use Gymnasium. Check Gym v3 equations directly.
        if key in ("swimmer", "hopper"):
            speed = (actual.state[0] - data["state"][t, 0]) / env.dt
            cost = (0.001 if key == "hopper" else 0.0001) * np.sum(record.action**2)
            exact(actual.reward, speed + float(key == "hopper") - cost)
        obs = actual.obs
    exact(obs, data["final_obs"])
    return {
        "id": index,
        "steps": steps,
        "restored_steps": len(branch),
        "arrived": bool(data["arrived"].any()),
        "fell": bool(data["fell"].any()),
    }


def transfer(key):
    """Use the archived SB3 version and compare against observations before the action."""
    from transfer.actor import load
    from transfer.reference import Reference
    from transfer.tasks import make

    errors = {}
    with closing(make(key)) as env:
        actor, archive = load(key)
        if actor.moments is not None:
            # Inspect the bytes independently of the extractor. Never unpickle the archive.
            # https://docs.python.org/3/library/pickletools.html#pickletools.genops
            spec = next(s for s in read("configs/transfer.json") if s["key"] == key)
            path = MODELS / "policies" / spec["model"].split("/")[-1] / "vec_normalize.pkl"
            ops = [a for _, a, _ in pickletools.genops(checked(path, spec["sha256"][path.name]))]
            fields = ops[ops.index("obs_rms") : ops.index("ret_rms")]
            mean, variance = (np.frombuffer(v, "<f8") for v in fields if isinstance(v, bytes))
            exact(mean, actor.moments["mean"])
            exact(variance, actor.moments["variance"])
        manifest = read(Path("results/transfer") / key / "pilot/summary.json")
        with closing(Reference(actor, archive)) as ref:
            if ref.module.device.type != "cpu":
                raise RuntimeError("Unexpected transfer device")
            rows = [transfer_episode(i, env, actor, ref, manifest, errors) for i in (0, 16, 31)]
    return {"max_abs": errors, "pilot": rows, "normalized": actor.moments is not None}
