# Reproducing the transfer setup

Start in the project root. Install the pinned study dependencies with `uv sync --frozen` and set `MODEL_DIR` in the local `.env` file to the shared model cache. The [actor inventory](../reports/controller-sources.md) gives the saved releases and the [configuration](../configs/transfer.json) gives the content checksums. These commands do not call a trained controller.

```powershell
uv run --frozen python scripts/check_sources.py --download
uv run --frozen python scripts/transfer_setup.py
uv run --frozen pytest -q tests/test_legacy.py tests/test_sources.py
```

[Setup](../scripts/transfer_setup.py) imports the [Gym 0.21.0 source](https://pypi.org/project/gym/0.21.0/) directly. Files go under the ignored `artifacts/transfer` directory. Only a separate reference process prepends these paths to its Python imports. Keep the project's original versions of NumPy and PyTorch. The goal is to compare policy code on identical data. This does not recreate the original Python interpreter, PyTorch release or operating system.

| Controller | Reference implementation | Qualification boundary |
| --- | --- | --- |
| MountainCar ARS | [SB3 Contrib 1.5.1a8](https://pypi.org/project/sb3-contrib/1.5.1a8/) and [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/) | Check the bounded output against a separate affine computation. |
| MountainCar PPO | [SB3 1.5.1a6 source](https://github.com/DLR-RM/stable-baselines3/tree/0fadc94df3d658dbfac1b727d5b7febf336e4a36) | The archive stores a version, not a commit. Use the [version bump](https://github.com/DLR-RM/stable-baselines3/blob/0fadc94df3d658dbfac1b727d5b7febf336e4a36/stable_baselines3/version.txt). Do not assume bitwise equivalence to the publisher's machine. |
| PointMass DDPG | [SB3 1.7.0](https://pypi.org/project/stable-baselines3/1.7.0/) and [Control Suite](https://pypi.org/project/dm-control/1.0.14/) | The publisher does not pin the original wrapper. Verify observation and action ordering. Report the replay as a compatible task. |
| Swimmer and Hopper | [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/), [Gym assets](https://github.com/openai/gym/tree/v0.21.0/gym/envs/mujoco/assets) and [MuJoCo 2.3.3](https://pypi.org/project/mujoco/2.3.3/) | Read Swimmer directly. Convert Hopper through the [MuJoCo 2.1.0 compiler](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0). Changes in numerical precision and simulator versions may affect later movement. |
| BipedalWalker | [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/), [Gym walker](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py) and [Box2D](https://pypi.org/project/Box2D/2.3.10/) | Check replay of the exact prefix in the same process, including both contacts and terrain. |

[Import reports](../results/sources/imports/) check optional packages, the task registry, and static simulator dimensions. These are preparation checks only. Results of the separate policy, movement and intervention tests belong to the [transfer protocol](../reports/transfer-protocol.md). The [primary Ant study](protocol.md) runs with a separate import path throughout.

## What happened to the foot

The [source XML](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/assets/hopper.xml#L27-L29) uses global coordinates and the string `0.13/2` in the foot’s frame. Current readers reject the [old frame convention](https://github.com/Farama-Foundation/Gymnasium/issues/597) or the string. The setup verifies the compiler archive against its published SHA-256, sends the original file to that utility and writes its local-coordinate export to a separate file. It leaves the Gym source untouched. The setup targets Windows and Linux x86-64. The local verification used Windows.

The [geometry test](../tests/test_legacy.py) checks the re-exported local frame and the world positions of the hinge and capsule at rest. The frame origin and capsule center are different points. The export can round numbers such as joint limits. Preserving these anchors does not establish that long trajectories will agree between different simulator versions.
