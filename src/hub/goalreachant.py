"""Run Farama's deterministic GoalReachAnt actor without opening the SB3 zip.

Run this file after downloading model.safetensors and example.json next to it.
The optional rollout uses the same fixed first destination as the study pilot.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

HERE = Path(__file__).resolve().parent


def load_actor(path=HERE / "model.safetensors"):
    """Build the four ReLU layers and the SAC mean head. Only tensors are read."""
    layers = []
    for width in (29, 256, 256, 256):
        layers.extend((nn.Linear(width, 256), nn.ReLU()))
    actor = nn.Sequential(*layers, nn.Linear(256, 8))
    actor.load_state_dict(load_file(path, device="cpu"), strict=True)
    return actor.eval()


@torch.inference_mode()
def action(actor, observation):
    """Apply the SB3 deterministic mean, tanh and Box unscaling for one state.

    https://github.com/DLR-RM/stable-baselines3/blob/v2.0.0/stable_baselines3/common/policies.py
    """
    obs = np.array(observation, dtype=np.float32, copy=True)
    if obs.shape != (29,) or not np.isfinite(obs).all():
        raise ValueError("Expected 29 finite values including the final goal offset")
    mu = actor(torch.from_numpy(obs).unsqueeze(0))
    return -1.0 + 0.5 * (mu.tanh().numpy()[0] + 1.0) * 2.0


def rollout(actor, example):
    """Replay the first fixed destination before the wrapper would replace it."""
    from gymnasium.envs.mujoco.ant_v4 import AntEnv

    env = AntEnv(exclude_current_positions_from_observation=False, reset_noise_scale=0.15)
    try:
        state, _ = env.reset(seed=example["body_seed"])
        for step in range(1001):
            # The policy sees a world-frame displacement in place of absolute x, y.
            offset = np.asarray(example["goal"]) - state[:2]
            distance = float(np.linalg.norm(offset))
            if distance <= 0.20 or step == 1000:
                return {"steps": step, "hit": distance <= 0.20, "end_distance": distance}
            obs = np.concatenate((state[2:], offset))
            if step == 0:
                np.testing.assert_allclose(obs, example["observation"], rtol=0, atol=1e-10)
            # Farama's continuing wrapper ignores Ant-v4's unhealthy termination.
            state = env.step(action(actor, obs))[0]
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", action="store_true", help="Run the optional MuJoCo replay")
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = load_actor()
    example = json.loads((HERE / "example.json").read_text(encoding="utf-8"))
    actual = action(actor, example["observation"])
    np.testing.assert_allclose(actual, example["action"], rtol=0, atol=1e-6)
    print(json.dumps({"action": actual.tolist()}))
    if args.rollout:
        print(json.dumps(rollout(actor, example)))
