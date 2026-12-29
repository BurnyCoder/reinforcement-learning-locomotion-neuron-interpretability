"""Inventory only. Never invoke a policy or simulation during this stage.

The snapshot and file hashes in configs/transfer.json pin the exact upstream
training artifacts. Downloaded archives stay in the shared model cache.
"""

import hashlib
import io
import json
import pickletools
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sources():
    """Preserve the preregistered order and exact Hub revisions."""
    return json.loads(Path("configs/transfer.json").read_bytes())


def verified(path: Path, checksum: str) -> bytes:
    """Check all bytes, including locally cached downloads, before reading them."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return raw


def artifacts(spec, cache: Path, download=False):
    """Reuse the Hugging Face CLI's revision-specific download logic."""
    folder = cache / "policies" / spec["model"].split("/")[1]
    if download and not all((folder / f).exists() for f in spec["sha256"]):
        subprocess.run(
            [
                "hf",
                "download",
                spec["model"],
                *spec["sha256"],
                "--revision",
                spec["revision"],
                "--local-dir",
                str(folder),
                "--quiet",
            ],
            check=True,
        )
    return {f: verified(folder / f, sha) for f, sha in spec["sha256"].items()}


def normalizer(raw, width):
    """Read two fixed float64 arrays and two scalars, without executing pickle.

    This parser is deliberately limited to the five pinned VecNormalize layouts.
    https://docs.python.org/3/library/pickletools.html#pickletools.genops
    https://github.com/DLR-RM/stable-baselines3/blob/v1.5.0/stable_baselines3/common/vec_env/vec_normalize.py
    """
    ops = [
        (op.name, value)
        for op, value, _ in pickletools.genops(raw)
        if op.name not in {"BINPUT", "LONG_BINPUT", "MEMOIZE"}
    ]

    def index(label, begin=0):
        return next(i for i, (_, a) in enumerate(ops) if i >= begin and a == label)

    if ops[index("norm_obs") + 1][0] != "NEWTRUE":
        raise ValueError("The archived observation normalizer must be enabled")
    start = index("obs_rms")
    mean = index("mean", start)
    var = index("var", mean)
    count = index("count", var)
    if "f8" not in [arg for _, arg in ops[mean:var]]:
        raise ValueError("Expected float64 observation statistics")

    def vector(start, end):
        parts = [arg for _, arg in ops[start:end] if isinstance(arg, bytes) and len(arg) == 8 * width]
        if len(parts) != 1:
            raise ValueError("Unexpected observation statistic dimensions")
        result = np.frombuffer(parts[0], dtype="<f8")
        if not np.isfinite(result).all():
            raise ValueError("Invalid normalizer statistic")
        return result

    mu, variance = vector(mean, var), vector(var, count)
    clip, epsilon = (float(ops[index(key) + 1][1]) for key in ("clip_obs", "epsilon"))
    if (variance < 0).any() or not (clip > 0 and epsilon > 0):
        raise ValueError("Invalid normalization constants")
    return {"mean": mu, "variance": variance, "clip": clip, "epsilon": epsilon}


def architecture(spec, archive):
    """Inspect affine tensor dimensions without deserializing the SB3 environment.

    https://stable-baselines3.readthedocs.io/en/v1.5.0/guide/save_format.html
    https://docs.pytorch.org/docs/stable/notes/serialization.html
    """
    import torch

    with ZipFile(io.BytesIO(archive)) as bundle:
        version = bundle.read("_stable_baselines3_version").decode().strip()
        meta = json.loads(bundle.read("data"))
        payload = bundle.read("policy.pth")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    algorithm = spec["model"].split("/")[-1].split("-")[0]
    names = {
        "ars": ["action_net.0", "action_net.2"],
        "ppo": ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"],
        "ddpg": ["actor.mu.0", "actor.mu.2", "actor.mu.4"],
    }[algorithm]
    widths = list(meta["observation_space"].get("_shape", meta["observation_space"].get("shape")))
    if len(widths) != 1:
        raise ValueError("Expect a flat Box observation")
    weights = []
    for name in names:
        w, b = (state[f"{name}.{key}"] for key in ("weight", "bias"))
        if w.shape != (len(b), widths[-1]) or b.ndim != 1:
            raise ValueError(f"Inconsistent tensor {name}")
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (w, b)):
            raise ValueError(f"Invalid parameter in {name}")
        weights.append((w, b))
        widths.append(len(b))
    space = meta["action_space"]
    if space.get("_shape", space.get("shape")) != [widths[-1]]:
        raise ValueError("Action shape does not match the final tensor")
    info = {
        "sb3": version,
        "timesteps": meta["num_timesteps"],
        "seed": meta["seed"],
        "widths": widths,
        "algorithm": algorithm,
        "action_layers": names,
        "use_sde": meta.get("use_sde", False),
        "policy_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return info, weights


def inspect(spec, cache, download=False):
    """Summarize source metadata and previous published evaluations only."""
    files = artifacts(spec, cache, download)
    name = spec["model"].split("/")[1]
    info, _ = architecture(spec, files[f"{name}.zip"])
    if spec["normalize"]:
        normalizer(files["vec_normalize.pkl"], info["widths"][0])
    if ("TimeFeatureWrapper" in files["config.yml"].decode()) != spec["time_feature"]:
        raise ValueError("Unexpected time feature")
    if files["env_kwargs.yml"].strip() != b"{}":
        raise ValueError("Review non-default environment options")
    published = json.loads(files["results.json"])
    stats = {
        key: published[key]
        for key in ("mean_reward", "std_reward", "n_eval_episodes", "is_deterministic")
    }
    return {**spec, **info, "source_evaluation": stats}


def table(entries):
    """Do not mix original authors' rewards with our measurements."""
    rows = [
        "# Archived transfer controllers",
        (
            "These are source records, before any transfer replay. Return is the original publisher’s episode reward. "
            "Each environment defines its own reward. Comparing return across tasks would be misleading."
        ),
        (
            "| Upstream snapshot | SB3 | Seed | Saved steps | Input → hidden → output | Observation transform | Source return ± SD | Episodes |\n"
            "| --- | --- | ---: | ---: | --- | --- | ---: | ---: |"
        ),
    ]
    for row in entries:
        base = f"https://huggingface.co/{row['model']}"
        name = row["model"].split("/")[1]
        url = f"{base}/blob/{row['revision']}"
        dims = " → ".join(map(str, row["widths"]))
        stats = row["source_evaluation"]
        transform = ("Time then " if row["time_feature"] else "") + (
            "normalization" if row["normalize"] else "no saved normalizer"
        )
        rows[-1] += (
            f"\n| [{name}]({base}/tree/{row['revision']}) | {row['sb3']} | {row['seed']} | "
            f"{row['timesteps']:,} | {dims} | [{transform}]({url}/config.yml) | "
            f"[{stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}]({url}/results.json) | "
            f"{stats['n_eval_episodes']} |"
        )
    count = sum(sum(entry["widths"][1:-1]) for entry in entries)
    rows.append(
        f"The saved policy tensors contain {count:,} hidden actor coordinates across these archives. "
        "The value function, critic, action mean and exploration parameters are excluded. "
        "Architecture checks do not establish simulator compatibility or successful replay."
    )
    rows.append(
        "See the [source hashes](../results/sources/transfer.json), [normalizer reader](../src/transfer/sources.py) "
        "and [run matrix](runs.md). Model weights and normalization files stay with their publishers."
    )
    return "\n\n".join(rows) + "\n"
