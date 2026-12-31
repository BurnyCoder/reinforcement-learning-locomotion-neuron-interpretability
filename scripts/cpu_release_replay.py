"""Reproduce the fixed CPU comparisons in reports/reviews/cpu-replay-design.md.

Run from the root with uv run --frozen python scripts/cpu_release_replay.py.
Collection and publication helpers never decide which comparisons pass.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PILOT = (0, 16, 31)
PAIRS = (0, 64, 127)
TEST = (*PAIRS, 128, 255)
LIMIT = 1e-6
HUB = Path("artifacts/hub-download")
# https://huggingface.co/api/models/BurnyCoder/GoalReachAnt/revision/70fa37e7162f2dd750f16b9b4c56c3673b9b6106?blobs=true
EXPORT = "04b661bf2dd59cc8806cdf095208d67299e383d39c966e6ad87777b098a789c0"


def compare(errors, name, actual, expected):
    """Keep maximum absolute errors without allowing empty or broadcast comparisons."""
    x, y = (np.asarray(z, dtype=float) for z in (actual, expected))
    if not x.size or x.shape != y.shape or not np.isfinite(x - y).all():
        raise ValueError(f"Invalid {name} comparison {x.shape} vs {y.shape}")
    errors[name] = max(errors.get(name, 0), float(np.max(np.abs(x - y))))


def selected(data, widths):
    """Check that the planned arms exist even when their effect is zero."""
    long = data["long"] if "long" in data else data["horizon"] > 5
    expected = {("original", -1, -1)}
    for i, width in enumerate(widths):
        expected.update({("sham", i, -1), ("whole", i, -1)})
        expected.update(("swap", i, j) for j in (0, width // 2, width - 1))
    for k, (name, i, j) in enumerate(zip(data["arm"], data["layer"], data["unit"], strict=True)):
        if (name, i, j) in expected or (name == "swap" and long[k]):
            expected.discard((name, i, j))
            yield k
    if expected:
        raise ValueError(f"Missing arms {expected}")


def ant_sources():
    """Verify Farama inputs, then capture the raw SAC decision before squashing."""
    from hub.goalreachant import action, load_actor
    from locomotion.ant import Actor
    from locomotion.checkpoint import ARCHIVE_NAME, ARCHIVE_SHA256
    from locomotion.parity import HERE, WRAPPER, official_policy
    from transfer.actor import Trace
    from transfer.sources import verified

    verified(HERE / "reach_goal_ant.py", WRAPPER)
    verified(HUB / ARCHIVE_NAME, ARCHIVE_SHA256)
    verified(HUB / "model.safetensors", EXPORT)
    if (HUB / "goalreachant.py").read_bytes() != Path("src/hub/goalreachant.py").read_bytes():
        raise ValueError("Hub executable differs from the checked source")
    sys.path[:0] = [str(HERE.resolve()), str(Path("artifacts/reference_packages").resolve())]
    import stable_baselines3
    from reach_goal_ant import GoalReachAnt

    if stable_baselines3.__version__ != "2.0.0":
        raise ValueError("Expected SB3 2.0.0")
    # Farama writes XML in the parent of a temporary directory.
    with tempfile.TemporaryDirectory(dir="artifacts") as work:
        old = tempfile.tempdir
        try:
            tempfile.tempdir = str(Path(work).resolve())
            # The pinned release runs in continuing mode. Its unused
            # non-continuing branch passes an extra argument to the hit test.
            env = GoalReachAnt(goal_threshold=0.20, continuing_task=True)
        finally:
            tempfile.tempdir = old
    sb3 = official_policy(env, HUB / ARCHIVE_NAME)
    model = Actor.load(HUB)
    export = load_actor(HUB / "model.safetensors")
    for a, b in zip(
        [*sb3.actor.latent_pi.parameters(), *sb3.actor.mu.parameters()],
        export.parameters(),
        strict=True,
    ):
        np.testing.assert_array_equal(a.detach().numpy(), b.detach().numpy())
    layers = list(sb3.actor.latent_pi)[1::2]
    signals = []
    for layer in [*layers, sb3.actor.mu]:
        layer.register_forward_hook(lambda m, args, y: signals.append(y.detach().numpy()[0]))

    def predict(x):
        signals.clear()
        command = sb3.predict(x, deterministic=True)[0]
        return Trace(x, tuple(signals[:-1]), signals[-1], command)

    def project(x):
        command, hidden, mu = model.forward(x)
        return Trace(x, tuple(hidden), mu, command)

    return env, layers, predict, project, lambda x: action(export, x)


def transfer_sources(key):
    """Use the archive-specific SB3 policy, including its real normalize_obs method."""
    from transfer.actor import load
    from transfer.reference import Reference
    from transfer.tasks import make

    actor, archive = load(key)
    library = Reference(actor, archive)
    module = library.module
    if key == "car-ars":
        sequence = module.action_net
    elif key == "pointmass":
        sequence = module.actor.mu
    else:
        sequence = module.mlp_extractor.policy_net
    layers = [sequence[2 * i + 1] for i in range(len(actor.widths))]
    return make(key), layers, library.trace, actor.trace, None


def fixed(trip, predict, project, export):
    """Hold input fixed so simulator divergence cannot account for command error."""
    errors = {}
    for t, saved in enumerate(trip["action"]):
        x = trip["obs"][t]
        upstream, local = predict(x), project(x)
        if export:
            compare(errors, "hub", export(x), upstream.action)
        for label, output in (("sb3", upstream), ("project", local)):
            compare(errors, label + "_action", output.action, saved)
            compare(errors, label + "_raw", output.raw, trip["mu" if export else "raw"][t])
            if not export:
                compare(errors, label + "_scaled", output.scaled, trip["scaled"][t])
            for i, h in enumerate(output.hidden):
                archived = trip["h"][t, i] if export else trip[f"h{i}"][t]
                compare(errors, label + "_hidden", h, archived)
        compare(errors, "project_vs_sb3", local.action, upstream.action)
    if not errors or "sb3_hidden" not in errors or "project_hidden" not in errors:
        raise ValueError("Empty action or hidden comparison")
    return {"decisions": len(trip["action"]), "max_abs": errors}


def patched(predict, layers, x, donor, name, layer, unit):
    """Replace the upstream module output for only the first command.

    https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook
    """
    import torch

    if name == "original":
        return predict(x)

    def replace(module, inputs, y):
        z = y.clone()
        source = torch.as_tensor(donor[layer])
        if name == "whole":
            z[0] = source
        elif name == "swap":
            z[0, unit] = source[unit]
        return z

    with layers[layer].register_forward_hook(replace):
        return predict(x)


def prefix(env, trip, data, side, ant):
    """Recreate recipient state from reset and recorded inputs without a snapshot."""
    if ant:
        env.reset(seed=int(data["seeds"][0]))
        env.goal = data["goals"][side].copy()
        env.ant_env.model.site_pos[env.target_site_id, :2] = env.goal
        state = env.ant_env.state_vector()
        return np.r_[state[2:], env.goal - state[:2]], state[:2]
    x = env.reset(int(trip["seed"]))
    for action in trip["action"][: data["times"][side]]:
        x = env.step(action).obs
    return x, env.state()


def interventions(env, trip, data, ant, layers, predict):
    """Exercise the saved edit on the actual library policy and compare its short path."""
    if not ant and not data["matched"]:
        return {"matched": False}
    errors = {}
    hidden = [predict(x).hidden for x in data["obs"]]
    rows = list(selected(data, list(map(len, hidden[0]))))
    decisions = 0
    for side in range(2):
        for k in rows:
            x, state = prefix(env, trip, data, side, ant)
            trajectory = data["xy" if ant else "trajectory"][side, k]
            compare(errors, "input", x, data["obs"][side])
            compare(errors, "start", state, trajectory[0])
            first = patched(
                predict, layers, x, hidden[1 - side], data["arm"][k], data["layer"][k], data["unit"][k]
            )
            compare(errors, "raw", first.raw, data["mu" if ant else "raw"][side, k])
            compare(errors, "action", first.action, data["action"][side, k])
            for t in range(5):
                command = first.action if t == 0 else predict(x).action
                compare(errors, "commands", command, data["commands"][side, k, t])
                if ant:
                    x = env.step(command)[0]
                    state = env.ant_env.data.qpos[:2]
                    # The wrapper replaces the goal upon arrival. Evaluate
                    # distance against the original recipient destination.
                    stop = env._within_goal_threshold(state, data["goals"][side])
                else:
                    step = env.step(command)
                    x, state, stop = step.obs, step.state, step.done
                compare(errors, "state", state, trajectory[t + 1])
                decisions += 1
                if stop:
                    break
            compare(errors, "prefix_length", t + 1, min(5, data["steps"][side, k]))
    return {"matched": True, "branches": 2 * len(rows), "decisions": decisions, "max_abs": errors}


def load_npz(file):
    """Materialize once to avoid repeated decompression of a long trip."""
    with np.load(file, allow_pickle=False) as archive:
        return dict(archive)


def run(key):
    """Process a single pinned library release in an isolated CPU interpreter."""
    import torch

    torch.set_num_threads(1)
    ant = key == "ant-sb3"
    root = Path("results/ant-sb3" if ant else f"results/transfer/{key}")
    env, layers, predict, project, export = ant_sources() if ant else transfer_sources(key)
    records = {}
    try:
        for split, indices in (("pilot", PILOT), ("test", TEST)):
            for i in indices:
                file = root / split / ("trips" if ant else "actor") / f"{i:04d}.npz"
                trip = load_npz(file)
                records[file.as_posix()] = fixed(trip, predict, project, export)
                if split == "test" and i in PAIRS:
                    pair = root / ("steering" if ant else "edits") / "test" / f"start_{i:03d}.npz"
                    records[pair.as_posix()] = interventions(
                        env, trip, load_npz(pair), ant, layers, predict
                    )
    finally:
        env.close()
    versions = {
        m: str(sys.modules[m].__version__)
        for m in ("numpy", "torch", "stable_baselines3", "mujoco", "gym", "gymnasium")
        if m in sys.modules
    }
    maxima = [max(row["max_abs"].values()) for row in records.values() if "max_abs" in row]
    matched = sum(row.get("matched", False) for row in records.values())
    return {
        "versions": versions,
        "records": records,
        "matched_pairs": matched,
        "max_abs": max(maxima),
        "pass": bool(matched and max(maxima) <= LIMIT),
    }


def main():
    """Protect the collection tree and report all archived comparisons by source path."""
    from concurrent.futures import ThreadPoolExecutor

    keys = ["ant-sb3", *[row["key"] for row in json.loads(Path("configs/transfer.json").read_bytes())]]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        HIP_VISIBLE_DEVICES="-1",
        MUJOCO_GL="disable",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    out = Path("results/cpu-release/replay.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="artifacts") as tmp:

        def worker(key):
            file = Path(tmp) / (key + ".json")
            subprocess.run([sys.executable, __file__, key, str(file)], env=env, check=True)
            return json.loads(file.read_bytes())

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = dict(zip(keys, pool.map(worker, keys), strict=True))
    report = {
        "device": "cpu",
        "atol": LIMIT,
        "rtol": 0,
        "hub_sha256": EXPORT,
        "design_sha256": hashlib.sha256(
            Path("reports/reviews/cpu-replay-design.md").read_bytes()
        ).hexdigest(),
        "controllers": results,
    }
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    if not all(row["pass"] for row in results.values()):
        raise SystemExit(f"Review discrepancies in {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path("src").resolve()))
    if len(sys.argv) == 1:
        main()
    else:
        from locomotion.runtime import log, save_json

        key, target = sys.argv[1:]
        log(f"Starting fixed CPU replay for {key}")
        result = run(key)
        save_json(target, result)
        log(f"{key} maximum discrepancy {result['max_abs']} across {len(result['records'])} files")
