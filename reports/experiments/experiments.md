# Experiment index

The [independent reconstruction](../reviews/independent-review.md) links the decisions to saved observations, paired comparisons and targeted CPU replays. The replays reuse existing cases and add no independent training seeds.

- [What the Ant films show after release](film-release/experiment.md) compares the same two moments across the archived starts. This descriptive comparison reuses the recorded movement tests. [Lessons](film-release/learnings.md).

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
| [BipedalWalker](walker/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0567 | inconclusive |

Qwen counts saved descriptions and Gemma counts completed question panels, including the rotated controls and failed attempts. The tree gap is test prediction skill for neurons minus skill for rotations. A dash means no estimate. An inconclusive language result can follow from reader calibration alone. Completing a test does not imply support for its hypothesis.

![Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.](../../docs/policies.svg)

Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.

How predictable was the activity? Tree and Linear predict ordinary neuron outputs on held-out trips. Mixed gives the same tree method random mixtures of each layer. Zero skill matches guessing the discovery mean. A score of one means zero squared error. The last three columns test Gemma separately on validation pairs with an exact rule, its reversal or no description.

| Controller | Tree | Mixed | Linear | Exact | Reversed | Absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ant | 0.1759 | 0.1160 | 0.2496 | 49.2% | 50.8% | 53.1% |
| Car · ARS | 0.8378 | 0.7750 | 0.6349 | 51.6% | 46.1% | 50.8% |
| Car · PPO | 0.8435 | 0.8514 | 0.8896 | 52.3% | 47.7% | 53.9% |
| PointMass | 0.7218 | 0.7180 | 0.6400 | 60.9% | 49.2% | 51.6% |
| Swimmer | 0.9485 | 0.9356 | 0.9539 | 63.3% | 57.0% | 62.5% |
| Hopper | 0.8747 | 0.7955 | 0.8268 | 49.2% | 44.5% | 50.8% |
| BipedalWalker | 0.6929 | 0.6362 | 0.8057 | 52.3% | 50.8% | 53.1% |

The paired interval favored individual neurons for 5 of 7 controllers (Ant, Car · ARS, Swimmer, Hopper, BipedalWalker), favored mixtures for Car · PPO and included zero for PointMass. The lower endpoint exceeded the proposed 0.02 margin for Ant, Car · ARS, Hopper, BipedalWalker. These are separate comparisons on fixed checkpoints. They share tasks and cannot estimate prevalence across trained policies.

Ant illustrates why the two questions differ. Its native tree score of 0.1759 exceeds the mixed score of 0.1160, yet the native linear rule scores 0.2496. This last comparison is descriptive. Gemma failed the calibration requirements for 7 of 7 controllers. A failed reader leaves the quality of the explanations unresolved.

### Can three rules drive the car?

On fresh starts the frozen replacement fit-03 passed the planned test. It uses rules for units 4, 8 and 11. It stores 26 numerical values compared with 65 in the original network. It reached the flag on 256 of 256 starts, compared with 256 for the original. The average difference in commands was 2.91% of the full motor range. Silencing unit 8 added an average of 284.7 decisions until arrival or the time limit in the replacement and 35.0 in the original. Under suppression, the replacement timed out on 8 of 510 visits and the original on 0 of 510. The test required the same direction of change. The magnitude differed substantially. [All versions, controls and interventions](ars-circuit/experiment.md)

![Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.](../../docs/ars-circuit.svg)

Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.

**Did we miss any activity?** 99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value. [All checked policies and recording counts](activity-sampling/experiment.md)

**A burst that the sampling missed.** Hopper neuron L1 U172 had a positive response on every one of 640 recorded discovery, validation and test trips. Across all trips, positive responses occurred only within the range of decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero. [See the prompt](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields).

![Hopper activity by decision. Orange lines mark the observations kept for the rules.](../../docs/hopper-activity.svg)

**Which observations did Qwen pick?** On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero. Here a simple predictor learns the sign from recorded trips. This leaves the original language result unchanged. [Estimates and limitations](rule-fields/experiment.md) · [Inspect each rule and its fields](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#rule-fields)
<!-- end-run-record -->

The [matched goal-switch study](foot-goal/experiment.md) follows the earlier Ant foot example and uses distinct reset seeds.
