"""Frozen deterministic transfer actors and post-activation edits.

Use one-row PyTorch affine operations when recording real movement. A batch
of edits is appropriate for algebraic checks, with its own rounding behavior.
See https://github.com/DLR-RM/stable-baselines3/blob/v1.5.0/stable_baselines3/common/policies.py
and the archive/version mapping in docs/transfer.md.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from dotenv import dotenv_values
from torch.nn.functional import linear

from locomotion.runtime import COUNT, read

from .sources import architecture, artifacts, normalizer, sources

KEYS = ("car-ars", "car-ppo", "pointmass", "swimmer", "hopper", "walker")


def stream(key, split, start, kind=0):
    """Stable independent named streams, including distinct streams for the two cars."""
    return int(
        np.random.SeedSequence(
            [20261229, 600 + KEYS.index(key), list(COUNT).index(split), start, kind]
        ).generate_state(1)[0]
    )


def standardize(raw, config):
    """SB3 VecNormalize uses the stored float64 moments before float32 conversion."""
    raw = np.asarray(raw)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid observation")
    if config is not None:
        z = (raw - config["mean"]) / np.sqrt(config["variance"] + config["epsilon"])
        raw = np.clip(z, -config["clip"], config["clip"])
    return raw.astype(np.float32, copy=False)


class Trace(NamedTuple):
    """Each field describes exactly the input to, or output of, the named operation."""

    scaled: np.ndarray
    hidden: tuple[np.ndarray, ...]
    raw: np.ndarray
    action: np.ndarray


class Actor:
    """Reconstruct only the path that chooses the action, with read/write access after each layer."""

    def __init__(self, key, params, moments):
        if key not in KEYS or len(params) < 2:
            raise ValueError("Unknown controller or missing hidden layers")
        self.key = key
        self.params = params
        self.moments = moments
        self.widths = tuple(len(b) for _, b in params[:-1])
        self.activate = torch.relu if key in ("car-ars", "pointmass", "hopper") else torch.tanh
        self.squash = key in ("car-ars", "pointmass")

    def _output(self, x):
        """SB3 clips PPO means, and rescales tanh for continuous ARS and DDPG.

        All these motor bounds are [-1, 1]. Keep even the final float32 rounding.
        https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/ars/policies.py
        """
        raw = linear(x, *self.params[-1])
        if self.squash:
            action = -1.0 + 0.5 * (torch.tanh(raw).numpy() + 1.0) * 2.0
        else:
            action = raw.clamp(-1, 1).numpy()
        return raw.numpy(), action

    @torch.inference_mode()
    def trace(self, obs):
        """Single-decision record. The time feature, if any, belongs to obs."""
        scaled = standardize(obs, self.moments)
        if scaled.shape != (self.params[0][0].shape[1],):
            raise ValueError("Incorrect input width")
        h = torch.from_numpy(scaled[None, :])
        hidden = []
        for layer in self.params[:-1]:
            h = self.activate(linear(h, *layer))
            hidden.append(h[0].numpy())
        raw, command = self._output(h)
        return Trace(scaled, tuple(hidden), raw[0], command[0])

    @torch.inference_mode()
    def resume(self, layer, hidden):
        """Continue downstream from a supplied vector or matrix of hidden values."""
        x = np.asarray(hidden, np.float32)
        if not (
            0 <= layer < len(self.widths)
            and x.ndim in (1, 2)
            and x.shape[-1] == self.widths[layer]
            and np.isfinite(x).all()
        ):
            raise ValueError("Invalid hidden-layer edit")
        h = torch.from_numpy(np.atleast_2d(x))
        for weight in self.params[layer + 1 : -1]:
            h = self.activate(linear(h, *weight))
        raw, action = self._output(h)
        return (raw[0], action[0]) if x.ndim == 1 else (raw, action)


def load(key):
    """Verify every file at the pinned revision each time a controller is used."""
    i = KEYS.index(key)
    spec = sources()[i]
    if spec["key"] != key:
        raise ValueError("Changed source order")
    files = artifacts(spec, Path(dotenv_values().get("MODEL_DIR", "artifacts/models")))
    archive = files[spec["model"].split("/")[1] + ".zip"]
    info, params = architecture(spec, archive)
    saved = read("results/sources/transfer.json")[i]
    if any(saved[k] != v for k, v in {**spec, **info}.items()):
        raise ValueError("Changed policy metadata")
    moments = normalizer(files["vec_normalize.pkl"], info["widths"][0]) if spec["normalize"] else None
    return Actor(key, params, moments), archive
