---
license: mit
library_name: stable-baselines3
pipeline_tag: reinforcement-learning
tags:
- sac
- mujoco
- gymnasium
- robotics
- continuous-control
- ant
- stable-baselines3
---

# GoalReachAnt · Soft Actor-Critic

This is a community mirror of the [Farama Foundation checkpoint]($source/GoalReachAnt_model.zip) for walking to a variable target on open ground. The policy receives the ant's current body state and the vector to the target. It returns one continuous control for each motor. This is a low-level controller. A maze would also need a way to choose intermediate destinations.

[Original archive](./GoalReachAnt_model.zip) · [Inference weights](./model.safetensors) · [Example input and output](./example.json) · [Checksums](./SHA256SUMS) · [License](./LICENSE)

| Reached the target | Timed out |
| --- | --- |
| ![First recorded success](./ant.gif) | ![Pilot timeout](./miss.gif) |

Both replays are [recorded engineering trials]($study/results/ant-sb3/pilot/trips), with different labeled playback speeds. The sphere shows the target and the circle in the top view shows the arrival radius.

## Run one action and one trip

With [uv](https://docs.astral.sh/uv/) and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli), download the standalone example. Review the short [inference script](./goalreachant.py) before running it.

~~~sh
hf download BurnyCoder/GoalReachAnt model.safetensors example.json goalreachant.py --local-dir GoalReachAnt
cd GoalReachAnt
uv run --no-project --python 3.11 --with torch --with safetensors --with numpy==1.26.4 python goalreachant.py
uv run --no-project --python 3.11 --with torch --with safetensors --with numpy==1.26.4 --with gymnasium==0.29.1 --with mujoco==2.3.7 python goalreachant.py --rollout
~~~

The first command checks the recorded motor vector within absolute tolerance 1e-6. The optional replay uses the first body seed and destination in the example, with the expected arrival after $steps actions. Floating-point differences across builds can accumulate during motion. This small example reproduces the movement to first arrival only. The [Farama wrapper]($source/reach_goal_ant.py) defines training rewards and replaces the goal on arrival.

## Controller and data

- **Provenance.** The [training code]($source/train_ant.py) uses Stable-Baselines3 (SB3) SAC. The saved metadata report SB3 $sb3, seed $seed, $trained environment steps and a $planned-step training budget. The weights are unchanged. No further training was performed here.
- **Input.** The vector contains $inputs values in the precise order listed in [example.json](./example.json). With Ant-v4 configured to include absolute coordinates, use `np.r_[state[2:], goal_xy - state[:2]]`. Offsets use fixed world axes. Use raw observations, without normalization.
- **Network.** $architecture. Each hidden layer uses ReLU. The action uses the hyperbolic tangent of the mean and SB3's Box rescaling. The $outputs motors are ordered as in [Ant-v4](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). Each command is bounded by −1 and 1.
- **Formats.** The original [SB3 ZIP format](https://stable-baselines3.readthedocs.io/en/v2.0.0/guide/save_format.html) includes serialized Python objects. Use trusted sources only. The [SafeTensors](https://huggingface.co/docs/safetensors/) export contains just the deterministic actor's hidden layers and mean head. Critics, optimizers and the stochastic scale head remain in the ZIP.

## Scope of the checks

On $starts [pilot starts]($study/results/ant-sb3/pilot/summary.json), the frozen controller reached $hits original destinations, including $zero initially inside the target. With the wrong target it reached $wrong. Success means a root-to-goal distance at most 0.20 within 1,000 decisions. Starts use separate body and goal seeds. These pilot outcomes are engineering checks on one simulated checkpoint. They establish neither real-world performance nor a mechanism for navigation.

[Reference comparison]($study/results/reference/comparison-0.29.1.json) · [Reproduction guide]($study/docs/reference.md) · [Neuron study](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) · [Interactive results](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/)

The [upstream repository](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/tree/$revision) provides the original checkpoint, environment and training code under its [MIT notice]($license). This independent redistribution includes that notice. Credit for the pretrained checkpoint belongs to its original contributors. The deterministic export, example and replays were prepared for the linked study.
