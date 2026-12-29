"""Original Gym and Control Suite tasks with uniform, explicitly bounded trials.

No reward enters the actor. We log simulator state separately from observations.
The first field is always horizontal position. See reports/transfer-protocol.md.
"""

from typing import NamedTuple

import numpy as np

from .actor import KEYS
from .legacy import activate, asset

ENV = (
    "MountainCarContinuous-v0",
    "MountainCarContinuous-v0",
    "point_mass/easy",
    "Swimmer-v3",
    "Hopper-v3",
    "BipedalWalker-v3",
)
CAR = ("position", "velocity")
FEATURES = {
    "car-ars": CAR,
    "car-ppo": CAR,
    "pointmass": ("x", "y", "vx", "vy"),
    "swimmer": (
        "front_angle",
        "joint_1",
        "joint_2",
        "vx",
        "vy",
        "front_rate",
        "rate_1",
        "rate_2",
        "time_left",
    ),
    "hopper": (
        "height",
        "body_tilt",
        "thigh",
        "leg",
        "foot",
        "vx",
        "vz",
        "tilt_rate",
        "thigh_rate",
        "leg_rate",
        "foot_rate",
    ),
    "walker": (
        "hull_tilt",
        "hull_rate",
        "vx_scaled",
        "vy_scaled",
        "hip_1",
        "hip_rate_1",
        "knee_1",
        "knee_rate_1",
        "contact_1",
        "hip_2",
        "hip_rate_2",
        "knee_2",
        "knee_rate_2",
        "contact_2",
        *(f"range_{j}" for j in range(10)),
    ),
}


class Step(NamedTuple):
    obs: np.ndarray
    state: np.ndarray
    reward: float
    arrived: bool
    fell: bool
    done: bool


def make(key):
    """Select the archived Gym registry and run each old library in a fresh process."""
    i = KEYS.index(key)
    gym, _ = activate(i)
    if i == 2:
        return Point(key)
    spec = gym.spec(ENV[i])
    cls = (Car, Car, None, Locomotor, Locomotor, Walker)[i]
    return cls(key, int(spec.max_episode_steps))


class Task:
    def __init__(self, key, cap):
        self.key = key
        self.width = len(FEATURES[key])
        self.cap = cap

    def spaces(self):
        action = self.env.action_space
        if not (np.all(action.low == -1) and np.all(action.high == 1)):
            raise ValueError("Unexpected motor bounds")
        self.motors = action.shape[0]

    def close(self):
        self.env.close()


class Car(Task):
    """Use Gym's initial double-valued position and its subsequent float32 states exactly."""

    def __init__(self, key, cap):
        super().__init__(key, cap)
        from gym.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv

        self.env = Continuous_MountainCarEnv()
        self.spaces()
        self.dt = 1.0

    def reset(self, seed):
        self.t = 0
        self.env.seed(seed)
        return self.env.reset()

    def state(self):
        return self.env.state.copy()

    def snapshot(self):
        return self.t, self.state()

    def restore(self, saved):
        self.t, x = saved
        self.env.state = x.copy()

    def step(self, action):
        self.t += 1
        obs, reward, goal, _ = self.env.step(action)
        return Step(obs, self.state(), reward, goal, False, goal or self.t >= self.cap)


class Walker(Task):
    """Restore by replay, preserving Box2D contact history and the terrain."""

    def __init__(self, key, cap):
        super().__init__(key, cap)
        from gym.envs.box2d.bipedal_walker import (
            FPS,
            TERRAIN_GRASS,
            TERRAIN_LENGTH,
            TERRAIN_STEP,
            BipedalWalker,
        )

        self.env = BipedalWalker()
        self.spaces()
        self.dt = 1 / FPS
        self.finish = (TERRAIN_LENGTH - TERRAIN_GRASS) * TERRAIN_STEP

    def reset(self, seed):
        # Reusing a b2World changed replay despite the same seed and an equal initial pose.
        # https://box2d.org/posts/2024/08/determinism/
        if self.env.hull is not None:
            self.env.world.contactListener = None
            self.env.world.contactListener_bug_workaround = None
            self.env.close()
            self.env = type(self.env)()
        self.t = 0
        self.prefix = []
        self.seed = seed
        self.env.seed(seed)
        return self.env.reset()

    def state(self):
        e = self.env
        return np.array(
            [*e.hull.position, *e.hull.linearVelocity, *e.legs[1].position, *e.legs[3].position]
        )

    def snapshot(self):
        return self.seed, tuple(self.prefix)

    def restore(self, saved):
        seed, prefix = saved
        self.reset(seed)
        for action in prefix:
            self.env.step(action)
        self.t = len(prefix)
        self.prefix = list(prefix)

    def step(self, action):
        self.t += 1
        self.prefix.append(action.copy())
        obs, reward, stop, _ = self.env.step(action)
        x = self.state()
        fell = bool(self.env.game_over or x[0] < 0)
        return Step(
            obs, x, reward, bool(x[0] > self.finish and not fell), fell, stop or self.t >= self.cap
        )


def integration(data):
    """These assets have no actuator dynamics or external forces. Retain the solver warm start."""
    return data.time, data.qpos.copy(), data.qvel.copy(), data.qacc_warmstart.copy(), data.ctrl.copy()


def restore_data(data, saved):
    """Restore arrays in place, keeping the renderer and engine's view of the same memory."""
    time, qpos, qvel, warm, ctrl = saved
    data.time = time
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.qacc_warmstart[:] = warm
    data.ctrl[:] = ctrl


class Locomotor(Task):
    """The Gymnasium 0.29.1 MuJoCo drivers implement the Gym v3 reward and observation equations."""

    def __init__(self, key, cap):
        super().__init__(key, cap)
        from gymnasium.envs.mujoco.hopper_v4 import HopperEnv
        from gymnasium.envs.mujoco.swimmer_v4 import SwimmerEnv

        base = HopperEnv if key == "hopper" else SwimmerEnv

        class LegacyAsset(base):
            def _initialize_simulation(self):
                # The release hardcodes an XML name. Replace just the path before loading.
                self.fullpath = str(asset(key).resolve())
                return super()._initialize_simulation()

        self.env = LegacyAsset()
        if self.env.model.na or self.env.frame_skip != 4:
            raise ValueError("Unexpected dynamics or step size")
        self.spaces()
        self.dt = float(self.env.dt)

    def observe(self, x):
        if self.key == "swimmer":
            # SB3's vector buffer uses the saved float32 observation dtype.
            return np.append(x, 1 - self.t / self.cap).astype(np.float32)
        return x

    def reset(self, seed):
        from gym.utils import seeding

        self.t = 0
        self.env.np_random = seeding.np_random(seed)[0]
        return self.observe(self.env.reset()[0])

    def state(self):
        return self.env.state_vector()

    def snapshot(self):
        return self.t, integration(self.env.data)

    def restore(self, saved):
        self.t, data = saved
        restore_data(self.env.data, data)

    def step(self, action):
        self.t += 1
        x, reward, fell, _, _ = self.env.step(action)
        return Step(
            self.observe(x), self.state(), reward, False, bool(fell), bool(fell or self.t >= self.cap)
        )


class Point(Task):
    """Control Suite easy uses position then velocity. The target is fixed at the origin."""

    def __init__(self, key):
        from dm_control import suite

        self.env = suite.load("point_mass", "easy", task_kwargs={"random": 0})
        super().__init__(key, int(self.env._step_limit))
        self.dt = self.env.control_timestep()
        self.p = self.env.physics
        spec = self.env.action_spec()
        self.motors = spec.shape[0]
        if not (
            np.all(spec.minimum == -1)
            and np.all(spec.maximum == 1)
            and self.p.model.na == 0
            and self.env._n_sub_steps == 1
            and self.p.legacy_step
        ):
            raise ValueError("Unexpected PointMass action limits or physical settings")
        self.radius = float(self.p.named.model.geom_size["target", 0])

    def state(self):
        return self.p.get_state()

    def observe(self, step):
        if tuple(step.observation) != ("position", "velocity"):
            raise ValueError("Unexpected PointMass observation order")
        return np.concatenate(list(step.observation.values())).astype(np.float32)

    def reset(self, seed):
        self.t = 0
        self.env.task.random.seed(seed)
        return self.observe(self.env.reset())

    def snapshot(self):
        return self.t, integration(self.p.data)

    def restore(self, saved):
        import mujoco

        self.t, data = saved
        self.env._step_count = self.t
        self.env._reset_next_step = False
        restore_data(self.p.data, data)
        # Control Suite's Euler split finishes the previous call with mj_step1.
        # https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/mujoco/engine.py
        mujoco.mj_step1(self.p.model.ptr, self.p.data.ptr)

    def step(self, action):
        self.t += 1
        step = self.env.step(action)
        goal = self.p.mass_to_target_dist() <= self.radius
        return Step(self.observe(step), self.state(), step.reward, bool(goal), False, step.last())
