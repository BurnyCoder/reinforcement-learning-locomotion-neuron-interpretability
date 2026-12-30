# Experiment index

- [Hopper speed from start to finish](hopper-hold/experiment.md) compares whole-trip suppression with the intact policy, individual peers and random directions. [Lessons](hopper-hold/learnings.md).

- [Sustained Ant interventions](ant-hold/experiment.md) use new starts for a longer edit and separate control arms. [Lessons](ant-hold/learnings.md).

- [GoalReachAnt](ant/experiment.md) is the first controller. The [workload and comparison table](../runs.md) covers the whole proposed roster. A checkpoint is a saved set of network weights. A reset is one fresh starting condition, and does not add a training seed.
- See the [automatic summary](../summary.md) and [lessons](learnings.md).

<!-- run-record -->
| Controller | Stage | Neurons | Qwen | Gemma | Tree gap | Language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GoalReachAnt](ant/experiment.md) | Neuron study complete | 1,024 | 2,048 | 2,048 | +0.0599 | inconclusive |
| [MountainCar ARS](car-ars/experiment.md) | Neuron study complete | 16 | 32 | 32 | +0.0628 | inconclusive |
| [MountainCar PPO](car-ppo/experiment.md) | Neuron study complete | 128 | 256 | 256 | -0.0079 | inconclusive |
| [PointMass](pointmass/experiment.md) | Neuron study complete | 500 | 1,000 | 1,000 | +0.0038 | inconclusive |
| [Swimmer](swimmer/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0129 | inconclusive |
| [Hopper](hopper/experiment.md) | Neuron study complete | 512 | 1,024 | 1,024 | +0.0792 | inconclusive |
| [BipedalWalker](walker/experiment.md) | Inputs frozen | 128 | 256 | 0 | — | inconclusive |

Qwen counts saved descriptions and Gemma counts completed question panels, including the rotated controls and failed attempts. The tree gap is test prediction skill for neurons minus skill for rotations. A dash means no estimate. An inconclusive language result can follow from reader calibration alone. Completing a test does not imply support for its hypothesis.

![Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.](../../docs/policies.svg)

Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.

**Did we miss any activity?** 99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value. [All checked policies and recording counts](activity-sampling/experiment.md)

**A burst that the sampling missed.** Hopper neuron L1 U172 fired on every one of 640 recorded discovery, validation and test trips. It fired only at decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero. [See the prompt](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields).

![Hopper activity by decision. Orange lines mark the observations kept for the rules.](../../docs/hopper-activity.svg)

**Which observations did Qwen pick?** On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero. Here a simple predictor learns the sign from recorded trips. This leaves the original language result unchanged. [Estimates and limitations](rule-fields/experiment.md) · [Inspect each rule and its fields](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#rule-fields)
<!-- end-run-record -->

The [matched goal-switch study](foot-goal/experiment.md) follows the earlier Ant foot example and uses distinct reset seeds.
