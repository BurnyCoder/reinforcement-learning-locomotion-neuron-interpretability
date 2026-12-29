"""Farama's goal-reaching Ant, instrumented for frozen-policy counterfactuals.

The original environment replaces the target on arrival. Here the experiment
retains it, inspects the first hit and externally applies the horizon.
https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import mujoco
import numpy as np
from gymnasium.envs.mujoco import ant_v4

from .checkpoint import load_actor_arrays

# The actuators start at leg four, while joint state starts at leg one.
# https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml
JOINTS = tuple(f"{joint}_{leg}" for leg in range(1, 5) for joint in ("hip", "ankle"))
ACTION_NAMES = JOINTS[-2:] + JOINTS[:-2]
OBS_NAMES = (
    "torso_z", "quat_w", "quat_x", "quat_y", "quat_z", *JOINTS,
    "vx", "vy", "vz", "omega_x", "omega_y", "omega_z",
    *(f"{joint}_velocity" for joint in JOINTS), "goal_dx", "goal_dy",
)
# This overrides the goal wrapper's default 0.30. The marker radius is visual only.
# https://github.com/Farama-Foundation/minari-dataset-generation-scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L31-L55
GOAL_THRESHOLD = 0.20
PATCH = tuple[int, Callable[[np.ndarray], np.ndarray]]


@dataclass(frozen=True)
class Actor:
    """Four post-ReLU recordings and one pre-squash action mean, with no critic."""

    weights: tuple[np.ndarray, ...]
    biases: tuple[np.ndarray, ...]

    def __post_init__(self):
        """Reject unexpected checkpoint layouts before recording any behavior."""
        import torch

        widths = (29, 256, 256, 256, 256, 8)
        if len(self.weights) != 5 or len(self.biases) != 5:
            raise ValueError("Expected five affine maps")
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            if w.shape != (widths[i + 1], widths[i]) or b.shape != (widths[i + 1],):
                raise ValueError(f"Unexpected actor tensor dimensions in layer {i}")
            for array in (w, b):
                if array.dtype != np.float32 or not np.isfinite(array).all():
                    raise ValueError(f"Expected finite float32 weights in layer {i}")
                array.flags.writeable = False
        # Own a single CPU copy per tensor. Never expose the read-only NumPy
        # checkpoint arrays as writable storage to PyTorch or a patch callback.
        layers = tuple(
            (torch.tensor(w, device="cpu"), torch.tensor(b, device="cpu"))
            for w, b in zip(self.weights, self.biases, strict=True)
        )
        object.__setattr__(self, "_layers", layers)

    @classmethod
    def load(cls, directory: Path) -> "Actor":
        """Read the pinned state dictionary once per worker."""
        return cls(*load_actor_arrays(directory))

    def forward(self, obs: np.ndarray, *, patch: PATCH | None = None):
        """Return actions, hidden values and means with arbitrary leading batch axes.

        A patch replaces one *post*-activation array before downstream computation.
        No further rectification is applied to an edited value.
        """
        import torch
        from torch.nn import functional as F

        # A contiguous, writable copy also accepts read-only and reversed views.
        values = np.array(obs, dtype=np.float32, order="C", copy=True)
        if values.shape[-1:] != (29,) or (patch is not None and patch[0] not in range(4)):
            raise ValueError("Expected 29 features and a patch layer in 0..3")
        leading = values.shape[:-1]
        trace = []
        with torch.inference_mode():
            # SB3 adds a batch axis for single observations. Retain its exact
            # Linear and ReLU kernels, including the affine bias accumulation.
            # https://github.com/DLR-RM/stable-baselines3/blob/v2.0.0/stable_baselines3/sac/policies.py#L133-L172
            x = torch.from_numpy(values.reshape(-1, 29))
            for layer in range(4):
                x = F.relu(F.linear(x, *self._layers[layer]))
                hidden = x.numpy().reshape(*leading, 256)
                if patch is not None and patch[0] == layer:
                    replacement = np.array(patch[1](hidden), dtype=np.float32, order="C", copy=True)
                    if replacement.shape != hidden.shape or not np.isfinite(replacement).all():
                        raise ValueError("A patch must preserve shape and yield finite values")
                    hidden = replacement
                    x = torch.from_numpy(hidden.reshape(-1, 256))
                trace.append(hidden)
            mu = F.linear(x, *self._layers[4])
            # Deterministic SquashedDiagGaussianDistribution uses torch.tanh.
            # SB3 then unscales in NumPy, preserving float32 rounding even for [-1, 1].
            # https://github.com/DLR-RM/stable-baselines3/blob/v2.0.0/stable_baselines3/common/policies.py#L314-L351
            scaled = torch.tanh(mu).numpy()
            action = -1.0 + 0.5 * (scaled + 1.0) * 2.0
            return action.reshape(*leading, 8), np.stack(trace, axis=-2), mu.numpy().reshape(*leading, 8)

    def reference(self, obs: np.ndarray) -> np.ndarray:
        """Independently apply PyTorch's affine maps and deterministic SAC mode.

        https://github.com/DLR-RM/stable-baselines3/blob/v2.0.0/stable_baselines3/sac/policies.py#L133-L172
        """
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            x = torch.tensor(obs, dtype=torch.float32)
            for i, (weight, bias) in enumerate(zip(self.weights, self.biases)):
                x = F.linear(x, torch.tensor(weight), torch.tensor(bias))
                if i < 4:
                    x = F.relu(x)
            return (0.5 * (torch.tanh(x) + 1.0) * 2.0 - 1.0).numpy()


@dataclass(frozen=True)
class Snapshot:
    """All state needed for the next physical transition and its recorded reward."""

    integration: np.ndarray
    torso_position: np.ndarray
    goal: np.ndarray
    body_rng: dict
    goal_rng: dict
    elapsed: int


class Ant:
    """One open-ground Ant-v4 with a fixed target and externally scored episodes."""

    # The integration state includes solver warm starts, controls and simulation time.
    # https://mujoco.readthedocs.io/en/2.3.7/APIreference/APItypes.html#mjstate
    _spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, render_mode: str | None = None):
        """Mirror the upstream site and reset distribution, without a maze planner."""
        xml = ElementTree.parse(Path(ant_v4.__file__).parent / "assets" / "ant.xml")
        ElementTree.SubElement(
            xml.find("worldbody"), "site", name="target", pos="0 0 0.75",
            size="0.25", rgba="1 0 0 0.7", type="sphere",
        )
        # Use a unique file per constructor, unlike the upstream shared temp filename.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "goal_ant.xml"
            xml.write(path)
            self.env = ant_v4.AntEnv(
                xml_file=str(path), reset_noise_scale=0.15,
                exclude_current_positions_from_observation=False, render_mode=render_mode,
            )
        self._site = self.env.model.site("target").id
        self._goal_rng = np.random.default_rng()
        self.elapsed = 0
        self.goal = np.zeros(2)

    @property
    def xy(self) -> np.ndarray:
        """Use root coordinates, as in the training wrapper's achieved goal."""
        return self.env.data.qpos[:2].copy()

    def _observation(self) -> np.ndarray:
        """Replace the two absolute coordinates with target offset in world axes."""
        data = self.env.data
        return np.concatenate((data.qpos[2:], data.qvel, self.goal - data.qpos[:2]))

    def set_goal(self, target: np.ndarray) -> np.ndarray:
        """Change target coordinates without consuming randomness or stepping."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise ValueError("Expected two finite horizontal goal coordinates")
        self.goal = target.copy()
        self.env.model.site_pos[self._site, :2] = self.goal
        return self._observation()

    def reset(self, body_seed: int, goal_seed: int) -> np.ndarray:
        """Use independent seeds, or equal seeds for the original reset check."""
        self._goal_rng = np.random.default_rng(int(goal_seed))
        angle = 2 * np.pi * self._goal_rng.uniform()
        radius = 10 * self._goal_rng.uniform()  # Uniform radius, not uniform area.
        self.set_goal(radius * np.array([np.cos(angle), np.sin(angle)]))
        self.env.reset(seed=int(body_seed))
        self.elapsed = 0
        return self._observation()

    def step(self, action: np.ndarray):
        """Advance five physics ticks. The caller handles first hits and timeouts."""
        _, _, unhealthy, _, info = self.env.step(action)
        self.elapsed += 1
        obs = self._observation()
        offset = obs[-2:]
        distance = float(np.linalg.norm(offset))
        # The source uses velocity projected on the *post-step* direction. At
        # exact coincidence no direction exists, so use zero and flag this case.
        velocity = (info["x_velocity"], info["y_velocity"])
        projected = np.dot(velocity, offset) / distance if distance else 0.0
        goal_reward = 10.0 * projected
        reward = goal_reward + info["reward_ctrl"] + info["reward_survive"]
        info.update(
            hit=distance <= GOAL_THRESHOLD, distance=distance, healthy=not unhealthy,
            goal_reward=goal_reward, exact_coincidence=distance == 0,
            contacts=int(self.env.data.ncon),
        )
        return obs, float(reward), info

    def snapshot(self) -> Snapshot:
        """Copy the solver state and the cached torso pose read before the next step."""
        env = self.env
        state = np.empty(mujoco.mj_stateSize(env.model, self._spec))
        mujoco.mj_getState(env.model, env.data, state, self._spec)
        return Snapshot(
            state, env.get_body_com("torso").copy(), self.goal.copy(),
            deepcopy(env.np_random.bit_generator.state),
            deepcopy(self._goal_rng.bit_generator.state), self.elapsed,
        )

    def restore(self, state: Snapshot) -> np.ndarray:
        """Restore without a forward solve that could change the saved warm start."""
        env = self.env
        mujoco.mj_setState(env.model, env.data, state.integration, self._spec)
        # Ant-v4 reads this derived field *before* mj_step recomputes kinematics.
        # https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/ant_v4.py#L312-L336
        env.data.body("torso").xpos[:] = state.torso_position
        env.np_random.bit_generator.state = state.body_rng
        self._goal_rng.bit_generator.state = state.goal_rng
        self.elapsed = state.elapsed
        return self.set_goal(state.goal)

    def close(self):
        """Release the optional renderer."""
        self.env.close()
