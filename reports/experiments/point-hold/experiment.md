<!-- run-record -->
# PointMass direction tests

[Protocol](../../point-hold-protocol.md) · [Raw records](../../../results/point-hold/) · [Review](../../reviews/22-point-holds.md) · [Reproduction](../../../docs/point-holds.md)

The trained controller tries to stay near the origin. A large displacement can show causal influence while harming task performance. We let the controller run for 250 decisions and hold one rectified output at its sampled discovery maximum for 80 decisions. The screen stops there. Replication includes 120 further decisions without the intervention. Each decision spans 0.02 simulated seconds. On 2 new pilot starts, restoration and reinsertion at both layers matched the original states and actions exactly across 1,600 commands including the unmodified arms.

The screen examined 500 units on 16 further starts. We ranked nonconstant units by the length of the average shift from the unedited position minus the root mean square distance to that average. The next direction must be at least a right angle from the first. The table gives screen means and the frozen direction of projection. Selection can inflate both effect sizes and separation.

| Unit | Held value | Shift x | Shift y | Axis x | Axis y | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 U142 | 6.4223 | +0.13040 | +0.12990 | +0.70845 | +0.70576 | +0.18243 |
| L1 U18 | 12.2385 | +0.01549 | -0.09882 | +0.15490 | -0.98793 | +0.09935 |

The joint directional test passed on 128 further paired starts. Project both shifts onto their respective frozen axes. Compare the angle between the two average displacement vectors. Each lower bound must exceed its cutoff. The one-sided tail is 0.05 divided by the number of tests. We resample whole resets together for all contrasts in 10,000 draws. The two-sided 95% intervals are descriptive.

| Contrast | Mean | 95% low | 95% high | Lower bound | Cutoff | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 U142 original | 0.18445 | 0.18421 | 0.18472 | 0.18415 | 0.01500 | Yes |
| L1 U142 peers | 0.14360 | 0.14337 | 0.14386 | 0.14332 | 0.00000 | Yes |
| L1 U142 random | 0.17254 | 0.16870 | 0.17635 | 0.16781 | 0.00000 | Yes |
| L1 U18 original | 0.09990 | 0.09984 | 0.09996 | 0.09983 | 0.01500 | Yes |
| L1 U18 peers | 0.14119 | 0.14116 | 0.14121 | 0.14115 | 0.00000 | Yes |
| L1 U18 random | 0.10288 | 0.09913 | 0.10667 | 0.09812 | 0.00000 | Yes |
| Separation (deg) | 126.38921 | 126.23172 | 126.56758 | 126.19967 | 60.00000 | Yes |

At the start of the hold 100.0% were within the target radius. Release and recovery give the percentage inside at those two instants. Distances are mean unsigned offsets from matched unedited positions. Outside counts the fraction of decisions during the hold with any hidden coordinate beyond its discovery range. Each control pools eight draws per start. The largest error in edit length was 1.7e-07.

| Arm | Release | Recovery | Offset | Residual | Outside |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 100.0% | 100.0% | 0.00000 | 0.00000 | 0.0% |
| L1 U142 hold | 0.0% | 100.0% | 0.18446 | 0.01015 | 4.6% |
| L1 U142 peers | 0.0% | 100.0% | 0.10155 | 0.00328 | 0.0% |
| L1 U142 random | 0.3% | 98.8% | 0.07303 | 0.00247 | 100.0% |
| L1 U18 hold | 0.0% | 100.0% | 0.09991 | 0.00354 | 0.0% |
| L1 U18 peers | 0.0% | 100.0% | 0.11189 | 0.00496 | 0.3% |
| L1 U18 random | 0.0% | 93.4% | 0.09872 | 0.00571 | 100.0% |

These estimates condition on one controller and on the states reached after the initial approach. Convergence toward a similar state can make different resets yield very similar responses. The test does not establish a direction code used spontaneously, or transfer to a different target.

[![Start 087, at release. The original path is teal, the first matched random direction purple and the selected unit orange. Gold outlines the goal. The scale is shared. Most control interventions also took the mass out of the goal. The joint result concerns the different predicted directions.](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.png)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4)

[Movie](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4) · [Poses](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/point-hold/replicate/087.npz)
<!-- end-run-record -->
