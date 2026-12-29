"""Stage a narrow public model mirror or independently verify its downloaded bytes."""

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from string import Template
from urllib.request import urlopen

import numpy as np
import torch
from dotenv import dotenv_values
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hub.goalreachant import action, load_actor, rollout
from locomotion.ant import ACTION_NAMES, OBS_NAMES
from locomotion.checkpoint import (
    ARCHIVE_NAME,
    ARCHIVE_SHA256,
    SOURCE_REVISION,
    fetch_checkpoint,
    load_actor_arrays,
)

ORIGIN = "Farama-Foundation/Minari-Dataset-Generation-Scripts"
LICENSE_SHA256 = "33cad67436247aec6465fc1be5ff075327bfc527851ca9e2340e3e3336cdd63e"
PILOT = Path("results/ant-sb3/pilot")
SOURCE = Path("src/hub")
PUBLIC = {
    ARCHIVE_NAME,
    "LICENSE",
    "model.safetensors",
    "README.md",
    "goalreachant.py",
    "example.json",
    "ant.gif",
    "miss.gif",
}


def read(path):
    """Load a single human-readable record."""
    return json.loads(path.read_bytes())


def sha(path):
    """Use raw file bytes, including text line endings, for the download check."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(folder: Path, cache: Path):
    """Export weights exactly once and use a strict allowlist for all other files."""
    folder.mkdir(parents=True, exist_ok=False)
    archive_path = fetch_checkpoint(cache)
    shutil.copyfile(archive_path, folder / ARCHIVE_NAME)
    weights, biases = load_actor_arrays(cache)
    # https://huggingface.co/docs/safetensors/api/torch
    tensors = {
        f"{i * 2}.{key}": torch.from_numpy(value)
        for key, arrays in (("weight", weights), ("bias", biases))
        for i, value in enumerate(arrays)
    }
    save_file(tensors, folder / "model.safetensors")
    with zipfile.ZipFile(archive_path) as archive:
        data = json.loads(archive.read("data"))
        sb3 = archive.read("_stable_baselines3_version").decode().strip()
    with urlopen(
        f"https://raw.githubusercontent.com/{ORIGIN}/{SOURCE_REVISION}/LICENSE", timeout=30
    ) as response:
        (folder / "LICENSE").write_bytes(response.read())
    if sha(folder / "LICENSE") != LICENSE_SHA256:
        raise ValueError("Upstream license changed")
    for item in ("ant.gif", "miss.gif"):
        shutil.copyfile(Path("docs") / item, folder / item)
    shutil.copyfile(SOURCE / "goalreachant.py", folder / "goalreachant.py")
    trip = read(PILOT / "trips/0000-actor.json")
    with np.load(PILOT / "trips/0000.npz", allow_pickle=False) as d:
        example = {
            "observation_names": OBS_NAMES,
            "action_names": ACTION_NAMES,
            "observation": d["obs"][0].tolist(),
            "action": d["action"][0].tolist(),
            "goal": d["goal"].tolist(),
            "body_seed": trip["body_seed"],
            "steps": trip["steps"],
            "end_distance": trip["end_distance"],
        }
    (folder / "example.json").write_text(json.dumps(example, indent=2) + "\n", newline="\n")
    pilot = read(PILOT / "summary.json")
    n = pilot["starts"]
    card = Template((SOURCE / "goalreachant_card.md").read_text(encoding="utf-8")).substitute(
        source=f"https://github.com/{ORIGIN}/blob/{SOURCE_REVISION}/scripts/D4RL/antmaze",
        revision=SOURCE_REVISION,
        license=f"https://github.com/{ORIGIN}/blob/{SOURCE_REVISION}/LICENSE",
        study="https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main",
        steps=trip["steps"],
        seed=data["seed"],
        sb3=sb3,
        trained=f"{data['num_timesteps']:,}",
        planned=f"{data['_total_timesteps']:,}",
        inputs=len(OBS_NAMES),
        outputs=len(ACTION_NAMES),
        architecture=" → ".join(map(str, [len(OBS_NAMES), *(len(b) for b in biases)])),
        starts=n,
        hits=round(pilot["success"]["actor"] * n),
        zero=pilot["time_zero"],
        wrong=round(pilot["success"]["shuffled"] * n),
    )
    (folder / "README.md").write_text(card, encoding="utf-8", newline="\n")
    if {p.name for p in folder.iterdir()} != PUBLIC:
        raise ValueError("Unexpected export content")
    sums = "".join(f"{sha(folder / f)}  {f}\n" for f in sorted(PUBLIC))
    (folder / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    print(sums)


def verify(folder: Path, original: Path):
    """Compare a fresh download with the local manifest, tensor values and pilot."""
    torch.set_num_threads(1)
    if (folder / "SHA256SUMS").read_bytes() != (original / "SHA256SUMS").read_bytes():
        raise ValueError("Changed manifest")
    digest = {f: sha(folder / f) for f in sorted(PUBLIC)}
    if digest[ARCHIVE_NAME] != ARCHIVE_SHA256 or digest["LICENSE"] != LICENSE_SHA256:
        raise ValueError("Changed upstream bytes")
    for f, value in digest.items():
        if value != sha(original / f):
            raise ValueError(f"Changed file {f}")
    weights, biases = load_actor_arrays(folder)
    actor = load_actor(folder / "model.safetensors")
    for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
        np.testing.assert_array_equal(actor[2 * i].weight.detach().numpy(), w)
        np.testing.assert_array_equal(actor[2 * i].bias.detach().numpy(), b)
    count, maximum = 0, 0.0
    for i in range(read(PILOT / "summary.json")["starts"]):
        with np.load(PILOT / f"trips/{i:04d}.npz", allow_pickle=False) as d:
            for x, expected in zip(d["obs"][: len(d["action"])], d["action"], strict=True):
                count += 1
                maximum = max(maximum, float(np.max(np.abs(action(actor, x) - expected))))
    if maximum > 1e-6 or not count:
        raise ValueError(f"{maximum} maximum error on {count} decisions")
    example = read(folder / "example.json")
    trip = rollout(actor, example)
    np.testing.assert_equal(trip["steps"], example["steps"])
    np.testing.assert_allclose(trip["end_distance"], example["end_distance"], rtol=0, atol=1e-6)
    return {
        "sha256": digest,
        "decisions": count,
        "motors": count * len(ACTION_NAMES),
        "max_absolute_error": maximum,
        "replay": trip,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-against", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=dotenv_values().get("MODEL_DIR", "artifacts/models")
    )
    args = parser.parse_args()
    if args.verify_against:
        print(json.dumps(verify(args.directory, args.verify_against), indent=2))
    else:
        stage(args.directory, args.cache)
