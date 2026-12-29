"""Reproduce the exact published Ant checkpoint without loading a pickled environment.

The archive layout is documented at
https://stable-baselines3.readthedocs.io/en/v2.0.0/guide/save_format.html .
We only read plain metadata and the verified state dictionary.
"""

import hashlib
import io
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

SOURCE_REVISION = "a8b7c7736451d422c46843876dccc0e078ec922b"
ARCHIVE_NAME = "GoalReachAnt_model.zip"
URL = (
    "https://raw.githubusercontent.com/Farama-Foundation/minari-dataset-generation-scripts/"
    f"{SOURCE_REVISION}/scripts/D4RL/antmaze/{ARCHIVE_NAME}"
)
# Digests measured independently before loading tensors from this upstream revision.
ARCHIVE_SHA256 = "f47b729c0966c8389d8474eef135a6fdb806ace9b10a51b49161a130b7322a54"
POLICY_SHA256 = "e3717980f35ba9dee11a02a3f963658efd73c17a9974ad7f1bb96733db6fb526"
LOGGER = logging.getLogger(__name__)


def _verify(payload: bytes, digest: str, name: str) -> bytes:
    """Verify bytes before using them, including bytes retrieved from the cache."""
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{name} SHA-256 mismatch. Expected {digest}.")
    return payload


def fetch_checkpoint(directory: Path) -> Path:
    """Cache a verified public archive atomically so concurrent workers see a full copy."""
    path = Path(directory) / ARCHIVE_NAME
    if path.exists():
        _verify(path.read_bytes(), ARCHIVE_SHA256, str(path))
        return path
    LOGGER.info("Downloading frozen Farama checkpoint from %s", URL)
    with urlopen(URL, timeout=60) as response:
        # One byte past the known length catches unexpectedly large responses too.
        payload = _verify(response.read(9_217_567), ARCHIVE_SHA256, ARCHIVE_NAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_actor_arrays(directory: Path) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Select the deterministic SAC path only, omitting critics and noise parameters."""
    import torch

    path = fetch_checkpoint(directory)
    payload = _verify(path.read_bytes(), ARCHIVE_SHA256, str(path))
    with ZipFile(io.BytesIO(payload)) as archive:
        data = json.loads(archive.read("data"))
        version = archive.read("_stable_baselines3_version").decode().strip()
        if (
            version != "2.0.0"
            or data["seed"] != 42
            or data["num_timesteps"] != 18_000_000
            or data["_total_timesteps"] != 30_000_000
            or data["policy_kwargs"]["net_arch"] != [256] * 4
            or data["observation_space"]["_shape"] != [29]
            or data["action_space"]["_shape"] != [8]
            or data["use_sde"]
        ):
            raise ValueError("Unexpected GoalReachAnt training metadata")
        LOGGER.info("Verified %s, SB3 %s, seed %d, %d steps", path, version, data["seed"], data["num_timesteps"])
        policy = _verify(archive.read("policy.pth"), POLICY_SHA256, "policy.pth")

    # Never deserialize the archive's cloudpickle strings or optimizer states.
    # https://docs.pytorch.org/docs/stable/notes/serialization.html#torch-load-with-weights-only-true
    state = torch.load(io.BytesIO(policy), map_location="cpu", weights_only=True)
    names = [f"actor.latent_pi.{index}" for index in (0, 2, 4, 6)] + ["actor.mu"]

    def arrays(field: str) -> tuple[np.ndarray, ...]:
        """Preserve PyTorch's output-by-input weight layout for each affine map."""
        return tuple(state[f"{name}.{field}"].detach().numpy() for name in names)

    return arrays("weight"), arrays("bias")
