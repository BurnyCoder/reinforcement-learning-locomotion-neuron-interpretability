"""Check the read/write actor against real SB3 policies in a fresh process.

All imports of old packages must occur after transfer.legacy.activate. The
reference runs the library's predict method and reads its activations using
forward hooks. Restore only tensors in strict mode. Do not execute archived
environment, scheduler or optimizer objects.
"""

import io
import json
from zipfile import ZipFile

import numpy as np
import torch

from .actor import KEYS, Trace
from .legacy import activate


def bounds(space):
    """Read flat floating point Box limits printed in the saved metadata."""
    shape = space.get("_shape", space.get("shape"))
    if space["dtype"] not in ("float32", "float64") or len(shape) != 1:
        raise ValueError("Unexpected observation or action space")
    low, high = (np.array(space[k].strip("[]").split(), dtype=space["dtype"]) for k in ("low", "high"))
    if low.shape != tuple(shape) or low.shape != high.shape or not np.all(low < high):
        raise ValueError("Corrupt space specification")
    return low, high


class Comparison:
    """Fail closed on missing layers, altered scales, excessive error or empty checks."""

    def __init__(self):
        self.rows = self.motors = self.hidden = 0
        self.error = {k: 0.0 for k in Trace._fields}

    def observe(self, a, b):
        """Compare every hidden value, including exact zeros, before reducing maxima."""
        for field in Trace._fields:
            x, y = getattr(a, field), getattr(b, field)
            if field != "hidden":
                x, y = (x,), (y,)
            for u, v in zip(x, y, strict=True):
                if u.shape != v.shape or not u.size:
                    raise ValueError(f"Unexpected reference shape for {field}")
                delta = np.max(np.abs(u.astype(float) - v))
                if not np.isfinite(delta):
                    raise ValueError(f"Invalid reference value for {field}")
                self.error[field] = max(self.error[field], float(delta))
        self.rows += 1
        self.motors += a.action.size
        self.hidden += sum(x.size for x in a.hidden)

    def summary(self):
        return {
            "decisions": self.rows,
            "motors": self.motors,
            "hidden_values": self.hidden,
            **{f"max_{k}_error": v for k, v in self.error.items()},
            "tolerance": 1e-6,
            "pass": self.rows > 0
            and self.motors > 0
            and self.hidden > 0
            and max(self.error.values()) <= 1e-6,
        }


def policy(key, spaces, meta):
    """Rebuild the library policy from the pinned plain-text configuration."""
    # The only non-JSON object in these kwargs is Hopper's nn.ReLU class.
    kwargs = {k: v for k, v in meta["policy_kwargs"].items() if not k.startswith(":")}
    if key == "car-ars":
        from sb3_contrib.ars.policies import ARSPolicy

        return ARSPolicy(*spaces, **kwargs), "action_net"

    # The old algorithms create an optimizer on construction. No training occurs.
    def zero_rate(progress):
        return 0.0

    if key == "pointmass":
        from stable_baselines3.td3.policies import TD3Policy

        return TD3Policy(*spaces, zero_rate, **kwargs), "actor.mu"
    from stable_baselines3.common.policies import ActorCriticPolicy

    if key == "hopper":
        if kwargs["activation_fn"] != str(torch.nn.ReLU):
            raise ValueError("Unexpected Hopper activation")
        kwargs["activation_fn"] = torch.nn.ReLU
    return ActorCriticPolicy(
        *spaces, zero_rate, use_sde=meta["use_sde"], **kwargs
    ), "mlp_extractor.policy_net"


class Reference:
    """Run the entire original deterministic decision path under fixed normalization."""

    def __init__(self, actor, archive):
        gym, sb3 = activate(KEYS.index(actor.key))
        self.version = sb3.__version__
        with ZipFile(io.BytesIO(archive)) as bundle:
            meta = json.loads(bundle.read("data"))
            params = torch.load(
                io.BytesIO(bundle.read("policy.pth")), map_location="cpu", weights_only=True
            )
        spaces = []
        for k in ("observation_space", "action_space"):
            low, high = bounds(meta[k])
            spaces.append(gym.spaces.Box(low, high, dtype=low.dtype))
        if not (np.all(spaces[-1].low == -1) and np.all(spaces[-1].high == 1)):
            raise ValueError("Incompatible motor limits")
        self.spaces = spaces
        self.module, path = policy(actor.key, spaces, meta)
        self.module.load_state_dict(params, strict=True)
        self.module.eval()
        self.normalizer = None
        if actor.moments is not None:
            # Apply VecNormalize.normalize_obs itself. Bypass vector-environment
            # construction so that even an accidental reset cannot change moments.
            from stable_baselines3.common.running_mean_std import RunningMeanStd
            from stable_baselines3.common.vec_env import VecNormalize

            v = VecNormalize.__new__(VecNormalize)
            v.obs_rms = RunningMeanStd(shape=spaces[0].shape)
            v.obs_rms.mean = actor.moments["mean"].copy()
            v.obs_rms.var = actor.moments["variance"].copy()
            v.norm_obs = True
            v.training = False
            v.clip_obs = actor.moments["clip"]
            v.epsilon = actor.moments["epsilon"]
            self.normalizer = v
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook
        self.outputs = []
        layers = dict(self.module.named_modules())
        names = [f"{path}.{2 * i + 1}" for i in range(len(actor.widths))]
        names.append(f"{path}.{2 * len(actor.widths)}" if actor.squash else "action_net")
        self.handles = [layers[k].register_forward_hook(self._record) for k in names]

    def _record(self, module, inputs, output):
        self.outputs.append(output.detach().numpy()[0].copy())

    def trace(self, obs):
        """Capture a single-row deterministic command for a shared raw observation."""
        self.outputs.clear()
        if self.normalizer is not None:
            obs = self.normalizer.normalize_obs(obs)
        obs = np.asarray(obs, dtype=self.spaces[0].dtype if self.normalizer is None else np.float32)
        action, _ = self.module.predict(obs, deterministic=True)
        if len(self.outputs) != len(self.handles):
            raise RuntimeError("Unexpected SB3 execution path")
        return Trace(obs, tuple(self.outputs[:-1]), self.outputs[-1], action)

    def close(self):
        """Leave no hooks attached after qualification."""
        for h in self.handles:
            h.remove()
