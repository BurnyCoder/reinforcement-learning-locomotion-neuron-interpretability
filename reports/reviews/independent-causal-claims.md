# Independent review of intervention and circuit claims

**Verdict.** Retain the narrow intervention results and the shallow MountainCar engineering result. The evidence supports several changes in behavior under imposed activations. It does not show that a single neuron normally represents a movement, that the reconstructed policy preserves the size of the original causal effect, or that training reliably produces the same circuits.

The [verification script](../../scripts/verify_causal_claims.py) reads the archived records without importing the study's scoring code. Run `uv run --frozen python scripts/verify_causal_claims.py` from the repository root to regenerate the [numerical evidence](../../results/independent/causal_claims.json) and estimates below. [Counterexamples](../../tests/test_independent_causal.py) test whether the verification can detect a changed bound and distinguish direction from distance.

## What the data show

The table gives paired means and ordinary two-sided 95% percentile intervals. Each row has its own units. The [full results](../../results/independent/causal_claims.json) include every selected Ant and transfer candidate, the sustained tests, controls and applicable one-sided limits. The statistical decisions use the respective protocols, including their separate correction families.

<!-- causal-estimates -->
| Contrast | Outcome | Mean | 95% interval |
| --- | --- | ---: | ---: |
| Ant, whole layer | signed displacement | 0.0070157 | -8.4698e-05 to 0.014521 |
| Ant, sustained alternative goal | signed displacement | -0.012801 | -0.026697 to 0.0013585 |
| Ant, foot hold in forward sector | tip height change | 0.16378 | 0.14073 to 0.18684 |
| Ant, same hold across bearings | tip height change | -0.0043465 | -0.047735 to 0.041558 |
| Ant, east minus south | difference in tip height effects | 0.25852 | 0.21532 to 0.30378 |
| PointMass | angle of mean release shifts in degrees | 126.39 | 126.23 to 126.57 |
| MountainCar, replacement minus original | steps to flag | -10.629 | -17.254 to -4.4485 |
| MountainCar, replacement minus original | return | -0.10913 | -0.21827 to -0.0022685 |
| MountainCar, replacement minus original | added decisions under suppression, capped | 249.63 | 228.84 to 270.72 |

On 256 unedited starts, the original and the replacement reached the flag 256 and 256 times respectively. Of 510 visits from 255 matched starts, the silenced replacement timed out on 8 and the silenced original on 0. Delay includes those timeouts.
<!-- end-causal-estimates -->

## Major concerns

**The short Ant test has limited sensitivity.** I used the [original protocol](../preregistration.md#h3--does-one-neuron-steer-the-ant), [engineering amendment](../amendment-01.md), [corrected screen](../../results/ant-sb3/steering/discovery/) and [test records](../../results/ant-sb3/steering/test/). The [screen commit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/76d63fd8) precedes the [test commit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/10061e9d). Git ancestry establishes repository order only. It cannot rule out earlier private trial runs.

The script recomputed the discovery winners, nearest peers, fixed tree permutations, held-out sign contrasts, directional displacement from the recorded coordinates and matched control differences. Discovery and test body seeds were disjoint. Both directions stayed together during resampling. Copying an entire layer recovered the donor action, and sham commands and short paths agreed exactly. None of the candidates passed all required contrasts. Even changing the whole goal failed to establish positive displacement on this short horizon. A failed test under these conditions leaves meaningful later effects possible.

The [pilot](../../results/ant-sb3/steering/pilot/summary.json) checks whether an unchanged path can receive a positive label. The [implementation](../../src/locomotion/steering.py) requires exact path equality, so resampling its zero differences gives zero by construction. This checks code behavior. It gives no empirical coverage guarantee under a variable null effect. The simultaneous percentile limits are approximate, especially in the extreme tails. A future confirmatory study should calibrate a movement-sensitive horizon on independent pilot starts and examine noisy null simulations before freezing its test.

**A command projection has a specific interpretation.** For a donor change vector *v* and edited change *w*, the [transfer protocol](../transfer-protocol.md#paired-interventions) scores the component of *w* along *v*. The squared distance to the donor changes by ‖*w*‖² − 2 *w*·*v*. A positive component alone cannot guarantee a closer command. The new distance counts below are post hoc diagnostics. Opposite directions share a start, so these counts are descriptive.

<!-- projection-example -->
For PointMass layer 1, unit 132, the command moved farther from the donor in 36 of 182 individual swaps with positive projection.
<!-- end-projection-example -->

The script recomputed [transfer](../../results/transfer/) discovery winners and held-out candidate command projections, including advantages over matched peers and random directions. It kept the missing MountainCar match out of the conditional estimate. The [physical matching rules](../../src/transfer/matching.py) select particular phases of movement. Unmatched states and later Walker behavior lie outside those comparisons. Exploratory intervals across many tasks and layers do not establish joint significance.

**Intervention strength and initial conditions matter.** The [first Ant holds](../ant-clamp-protocol.md) and [posture tests](../ant-posture-protocol.md) use separate replications. Recomputing the contrasts from recorded movement summaries and stability flags preserved the passing effects and both failed posture tests, spring and inversion. The [full-circle results](../../results/ant-posture/bearings/summary.json) weaken generalization of leftward travel and foot lift. The [foot interaction](../foot-goal-protocol.md) holds body and history paired across current targets. The chosen directions reflect earlier observations. A reversal of mean effects on new bodies need not occur on every body. The measured outcome is a distal tip height, not contact force. The [geometry](../../src/posture/geometry.py) uses the [model's joint and capsule layout](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml#L19-L65).

The intervention shares a constant activation with [Li et al., sections 3.2–3.4](https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf). The study screens behavioral changes directly instead of adopting their spectral selection. A prolonged clamp can create unusual combinations of responses, especially above the recorded maximum. Matched random edits can leave the natural activation range too. [Zhang and Nanda](https://arxiv.org/pdf/2309.16042#page=9) and [Makelov et al.](https://arxiv.org/pdf/2311.17030#page=25) give reasons to check sensitivity and causal interpretation in other architectures. Neither establishes that these controllers exhibit a particular failure mode.

## Further checks and limits

- **Additional tasks.** The [PointMass](../point-hold-protocol.md) comparison recovered the frozen-direction projections and angle between mean shifts from release positions. The [Hopper](../hopper-hold-protocol.md) speed comparisons recovered the gains using the entire scheduled duration, including after a fall. The [car suppression comparison](../car-hold-protocol.md) is exploratory because delays were known before these controls. Each contrast averages controls and directions within the starting state before [paired resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
- **H4a.** The [protocol](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/e8fe7b2d), [frozen choice](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/ffd86fd3) and [reserved results](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/2e1281b5) appear in that order. The recorded validation curve selects the frozen model among passing versions. The script replayed the original and selected [command sequences](../../results/ars-circuit/circuit/) with the [Gym equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L111), testing arrival before state rounding and charging for command energy. It also checked the intact and suppressed matched suffixes. The [paired success bound](../ars-circuit-protocol.md#outcomes-and-rejection-rule) uses separate [exact binomial limits](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) for gains and losses. Perfect observed arrival still permits a population deficit.
- **Interpretation of H4a.** The replacement reached the flag sooner on average with a lower mean return. The [acceptance test](../../results/ars-circuit/circuit/summary.json) checks the direction of the intervention. Its size increased substantially. The report now describes the time limit alongside the suppression estimate. The random comparator matches the number of rules but costs more scalars. This single draw cannot characterize alternative rule sets or establish minimality.
- **Scope.** This check uses stored Ant movement features for the held interventions, archived projection values for circuit swaps and the recorded validation eligibility flags. It does not independently refit the complete search or rerun the locomotion networks. The evidence concerns the released checkpoints. More starts narrow conditional uncertainty without sampling new training seeds. No result here justifies reopening a reserved split or retraining a policy.
