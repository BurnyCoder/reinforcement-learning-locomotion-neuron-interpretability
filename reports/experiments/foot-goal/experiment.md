# Ant · Moving the target from an identical pose

[Prospective test](../../foot-goal-protocol.md) · [Earlier examples](../../../docs/replay.md) · [Review](../../reviews/32-foot-goal.md) · [Interpretation](learnings.md)

Start with the [existing environment and checkpoint](../../../README.md) and the [frozen candidate](../../../results/ant-posture/freeze.json). These commands use the original CPU actor in the project environment. Collecting needs the checkpoint. Verification only needs the release files, including all recorded poses, and the simulator.

```powershell
uv run --frozen python scripts/measure.py foot-goal collect --jobs 3
uv run --frozen python -I scripts/foot_goal.py verify
uv run --frozen python run.py report
```

[The recorder](../../../src/foot_goal/trials.py) saves one file per body. The first axes of each outcome are warm-up direction, current target and condition in the order stored in the file. Direction order is east then south. Positions after an early hit repeat for the height average. The steps field counts decisions actually taken. Commands after the last real decision contain zero padding. [Verification](../../../src/foot_goal/audit.py) checks matching, sham equivalence, dose delivery, endpoint timing and tip geometry before [scoring](../../../src/foot_goal/analysis.py).

<!-- run-record -->
## Does the goal change the effect of the same hold?

The same hold raised the marked foot by 0.132 units for an eastern goal and lowered it by 0.127 for a southern one. The difference was 0.259 (95% interval 0.215 to 0.304). After averaging the two warm-ups, 56 of 64 bodies showed both signs. To the south, all four feet were lower on average and the torso dropped by 0.151. Relative to the torso the marked foot actually rose by 0.024 on average. The effect involves the whole gait.

The original film used a hold at twice the sampled maximum of L1 U165. We ran the same intervention on fresh bodies, using four unedited decisions toward each direction to prepare two poses. For each pose we placed the goal nine units east or south. Each comparison subtracts its own unedited gait at the same target. We resampled whole bodies, keeping both histories and all controls together.

| Foot 1 contrast | Mean | Low 95% | High 95% | Adj. low |
| --- | ---: | ---: | ---: | ---: |
| East minus south | +0.259 | +0.215 | +0.304 | +0.208 |
| East lift | +0.132 | +0.104 | +0.160 | +0.099 |
| South drop | +0.127 | +0.100 | +0.156 | +0.094 |
| Beyond peers | +0.311 | +0.284 | +0.339 | +0.279 |
| Beyond directions | +0.300 | +0.271 | +0.330 | +0.265 |

South drop is positive when the foot descends. The last two rows compare the difference between directions with the corresponding difference for eight peer neurons and eight random directions matched to the delivered change. All five one-sided lower bounds exceed zero after dividing the error budget among five contrasts. The middle two columns show ordinary two-sided percentile intervals. The bounds are approximate for this fixed controller.

| Hold | East | South | Difference | Stable |
| --- | ---: | ---: | ---: | ---: |
| Original | +0.000 | +0.000 | +0.000 | 85.5% |
| Sham | +0.000 | +0.000 | +0.000 | 85.5% |
| Twice maximum | +0.132 | -0.127 | +0.259 | 93.0% |
| Maximum | +0.036 | -0.063 | +0.099 | 88.7% |
| Peer holds | -0.038 | +0.014 | -0.052 | 74.9% |
| Random | -0.070 | -0.028 | -0.042 | 82.4% |

The second table uses the physical sign in both directions. Stability requires a healthy body with no inversion throughout the hold. All starts remain in the comparison. The lower dose is a descriptive check. The whole-body response and the greater-than-observed activation prevent a specific claim about the natural function of this neuron.

[See both targets from each pose](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html)

**[Watch the 24-second comparison](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2)** at half speed. Each chapter starts at the switch. East and south in the last two columns refer to the current target. A positive number means the held foot was higher on average than the original. The maximum is the highest activation in the discovery sample.

| Jump to | Warm-up | Neuron held at | East | South |
| --- | --- | --- | ---: | ---: |
| [0:00](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=0) | East | Twice sample maximum | +0.016 | -0.150 |
| [0:06](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=6) | South | Twice sample maximum | +0.199 | -0.109 |
| [0:12](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=12) | East | Sample maximum | -0.212 | -0.092 |
| [0:18](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=18) | South | Sample maximum | +0.087 | -0.050 |

The third chapter shows a counterexample. At the sampled maximum after an eastward warm-up, the foot drops for **both** targets. These rows describe a single body. The group estimates above use all the new bodies.

## History, posture and delivered changes

| First goal | Current goal | Tip 1 | Tip 2 | Tip 3 | Tip 4 | Torso | Tip 1 relative to torso |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| East | East | +0.120 | -0.171 | -0.154 | +0.101 | -0.028 | +0.148 |
| East | South | -0.147 | -0.155 | -0.187 | -0.183 | -0.179 | +0.032 |
| South | East | +0.143 | -0.028 | -0.023 | +0.136 | +0.017 | +0.127 |
| South | South | -0.107 | -0.067 | -0.074 | -0.138 | -0.123 | +0.016 |

Each value is the mean change from the original gait. The final column is a post hoc translation check. It subtracts torso height from tip height in world coordinates. Body rotation and joint changes can still contribute.

| Arm | Goal | Original tip | Arm tip | RMS change | Outside | Healthy | Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sham | East | 0.340 | 0.340 | 0.00 | 11.7% | 88.3% | 88.3% |
| sham | South | 0.210 | 0.210 | 0.00 | 16.6% | 82.8% | 82.8% |
| full | East | 0.340 | 0.472 | 20.42 | 100.0% | 90.6% | 89.8% |
| full | South | 0.210 | 0.083 | 21.86 | 100.0% | 96.1% | 96.1% |
| maximum | East | 0.340 | 0.376 | 7.22 | 13.6% | 86.7% | 86.7% |
| maximum | South | 0.210 | 0.147 | 9.08 | 14.1% | 90.6% | 90.6% |
| peers | East | 0.340 | 0.302 | 21.54 | 100.0% | 82.3% | 81.3% |
| peers | South | 0.210 | 0.224 | 21.41 | 100.0% | 69.4% | 68.5% |
| random | East | 0.340 | 0.270 | 20.42 | 100.0% | 88.0% | 86.8% |
| random | South | 0.210 | 0.181 | 21.86 | 100.0% | 79.9% | 77.9% |

RMS change is the mean across branches of the root-mean-square edit norm within each branch. Outside counts decisions with at least one layer coordinate outside the sampled discovery range. A sham changes no command, yet naturally occurring states can exceed a sampled range. Use that row for untreated range checks. The unedited recorder does not inspect hidden activations.

Across 5,120 branches there were 204,800 decisions after the switch, 512 warm-up decisions and 0 early arrivals. The largest absolute discrepancy in mean tip height against MuJoCo was 6.66e-16. The default replay is body 017, closest to the median difference across targets. The interaction was positive for 60 of 64 bodies.

The CPU rollout processes used 17.35% CPU and 2.58% of physical RAM on average. Machine-wide readings averaged 63.67% CPU, 87.01% RAM, 95.32% GPU and 71.55% VRAM during concurrent Hopper language inference. The GPU readings include other work. No external inference or training was used.
<!-- end-run-record -->
