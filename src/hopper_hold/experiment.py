"""Run matched trajectories of one fixed Hopper policy, resuming only exact starts.

Feedback matters. Even a single edited branch can visit different states, so
the action is recomputed from that branch's current observation at each step.
"""

import atexit
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import NamedTuple

import numpy as np
import torch

from locomotion.rollouts import sample_index
from locomotion.runtime import log, save_npz
from publication.status_read import publish_status
from transfer.actor import load
from transfer.tasks import make

from .design import BURST, COUNT, DRAWS, ROOT, STEPS, TARGETS, axes, locked


class Arm(NamedTuple):
    name: str
    layer: int = 0
    unit: int = 0
    axis: int = -1


def arms(plan):
    """Use one fixed order for selection, analysis and the film."""
    yield Arm("original")
    yield Arm("sham", 1)
    yield Arm("grid", *BURST)
    yield Arm("burst", *BURST)
    for k, (layer, unit) in enumerate(TARGETS):
        yield Arm(f"target-{k}", layer, unit)
        for j, index in enumerate(plan["peers"][k]):
            yield Arm(f"peer-{k}-{j}", layer, index)
        for j in range(DRAWS):
            yield Arm(f"dense-{k}-{j}", layer, unit, k * DRAWS + j)


def perturb(h, unit, axis):
    """Ablate one response or match the size of its ablation in this state."""
    z = h.copy()
    if axis is None:
        z[unit] = 0
    else:
        z += axis * float(h[unit])
    return z


def rollout(env, actor, seed, branches, directions):
    """Store all x paths and bounded commands, plus joint positions for the movie."""
    n = len(branches)
    if env.cap != STEPS or env.motors != 3 or actor.widths != (256, 256):
        raise ValueError("Unexpected Hopper configuration")
    grid = set(sample_index(STEPS))
    names = [a.name for a in branches]
    views = {"original": 0, "dense-1-0": 1, "target-1": 2}
    positions = np.empty((len(views), STEPS + 1, 6))
    x = np.empty((n, STEPS + 1))
    commands = np.zeros((n, STEPS, 3), np.float32)
    reward = np.zeros((n, STEPS))
    length = np.zeros(n, int)
    fell = np.zeros(n, bool)
    outside = np.zeros(n, int)
    dose = np.zeros(n, float)
    burst = np.zeros(STEPS, np.float32)
    residual = 0.0
    # A reset with the same seed must also reproduce MuJoCo integration state.
    initial = env.reset(int(seed))
    _, snapshot = env.snapshot()
    for b, a in enumerate(branches):
        obs = env.reset(int(seed))
        if not np.array_equal(obs, initial) or not all(
            np.array_equal(x0, x1) for x0, x1 in zip(env.snapshot()[1], snapshot, strict=True)
        ):
            raise ValueError("Nonidentical starting state")
        view = views.get(a.name)
        state = env.state()
        x[b, 0] = state[0]
        if view is not None:
            positions[view, 0] = state[:6]
        for t in range(STEPS):
            trace = actor.trace(obs)
            action = trace.action
            if a.name == "original":
                burst[t] = trace.hidden[BURST[0]][BURST[1]]
            elif a.name != "grid" or t in grid:
                h = trace.hidden[a.layer]
                axis = directions[a.axis] if a.axis >= 0 else None
                z = h if a.name == "sham" else perturb(h, a.unit, axis)
                outside[b] += int(z.min() < 0)
                if a.name != "sham":
                    size = float(h[a.unit])
                    dose[b] += size * size
                    if axis is not None:
                        residual = max(residual, abs(np.linalg.norm(z.astype(float) - h) - size))
                _, action = actor.resume(a.layer, z)
            step = env.step(action)
            commands[b, t] = action
            x[b, t + 1] = step.state[0]
            reward[b, t] = step.reward
            if view is not None:
                positions[view, t + 1] = step.state[:6]
            obs = step.obs
            if step.done:
                length[b] = t + 1
                fell[b] = step.fell
                x[b, t + 2 :] = step.state[0]
                if view is not None:
                    positions[view, t + 2 :] = step.state[:6]
                break
    return {
        "seed": seed,
        "names": np.array(names),
        "positions": positions,
        "x": x,
        "action": commands,
        "reward": reward,
        "length": length,
        "fell": fell,
        "outside": outside,
        "dose": dose,
        "burst": burst,
        "residual": residual,
        "dt": env.dt,
    }


def setup(plan):
    """Load verified Gym and controller once per fresh worker."""
    global _worker
    torch.set_num_threads(1)
    env = make("hopper")
    atexit.register(env.close)
    actor, _ = load("hopper")
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    _worker = env, actor, signature, list(arms(plan)), plan["seeds"]


def one(i):
    """Each atomic receipt is reusable only for the same lock and seed."""
    env, actor, signature, branches, seeds = _worker
    path = ROOT / f"trips/{i:03}.npz"
    values = seeds[i]
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if str(data["signature"]) != signature or int(data["seed"]) != values[0]:
                raise ValueError("Different plan or seed")
        return i
    row = rollout(env, actor, values[0], branches, axes(values[1:], 256))
    save_npz(path, **row, signature=signature)
    return i


def run(jobs):
    """The public CLI requires a previously saved lock. No starts are dropped."""
    plan = locked()
    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=get_context("spawn"), initializer=setup, initargs=(plan,)
    ) as pool:
        for i in pool.map(one, range(COUNT)):
            log(f"Hopper full trips {i + 1}/{COUNT}")
            publish_status(ROOT / "status.json", {"phase": "replay", "done": i + 1, "planned": COUNT})
