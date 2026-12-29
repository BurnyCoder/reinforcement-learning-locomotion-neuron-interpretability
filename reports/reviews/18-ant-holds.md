# Review of the sustained Ant results

The [protocol](../ant-clamp-protocol.md) was in place before the screen. The [frozen selection](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/24408eb5/results/ant-hold/freeze.json) was mirrored and [checked on the Hub](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability/blob/fc0351fb0267606c2649d4048229997e89093ff9/results/ant-hold/freeze.json) before replication. The narrow sector, goals, reset streams, effect signs, thresholds, multiplicity adjustment, selection order and illustration rule were all specified without using these bodies.

## Independent calculation

[Run the audit](../../scripts/audit_holds.py) on the archived rows. It rebuilds the goal-relative displacement by a determinant and the body yaw by [SciPy rotations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_euler.html). It checks the starting poses, recorded levels, end points, first hits, identity arms and sizes of the saved comparison interventions. Bootstrap frequency counts reweight the individual starts, averaging control draws within start. The [audit receipt](../../results/ant-hold/audit/replicate.json) and [full breakdown](../experiments/ant-hold/experiment.md) agree on every decision. The equality checks on complete trajectories cover the film arms stored in the archive. Other peer and random draws have summary rows, not independent movies.

## What survived replication?

Each predicted effect passed the prespecified tests in the narrow sector. The [raw signed contrasts](../../results/ant-hold/replicate/summary.json) include the median, the proportion of starts with the expected sign and the paired uncertainty. The ordinary intervals and the stricter lower bounds answer different questions. Estimates refer to variation in resets for one fixed policy, peer set and selection. They do not measure variation across training runs. The simultaneous percentile rule is an approximate bootstrap procedure.

## Competing explanations

- **Slowdown and turning overlap.** The unit selected for lost progress also changes rotation substantially. The turning manipulation loses considerable progress too. A descriptive name identifies the outcome on which a unit was selected. It confers no exclusive role. The importance of duration is evident in the smaller signed changes, sometimes reversing sign, after a single decision.
- **Stability and recovery differ.** The recorded upright and height criterion applies during the hold only. Reviewing the [trajectories](../../results/ant-hold/replicate) shows occasional upper height violations, including during recovery in the films. These can occur during jumps. Arrival within the limited observation window can follow an unhealthy step. Do not equate any height failure with permanent loss of balance. The unedited policy itself has stability failures on this set.
- **Torso angle is a projection.** A torso pitched nearly vertical can make projected yaw change rapidly. Unwrap the angle over time, show the arrow, report the median and fraction of supporting starts, and retain every outcome including awkward poses. Rotation of the shell need not equal steering toward a new destination.
- **Random directions travel outside the coordinate ranges.** Equal change in Euclidean length does not imply a natural hidden state, especially for a rectifier. The table shows near-universal range excursions on random edits. The matched single-unit peer test is therefore important. The selected holds also combine peaks with new inputs for which these peaks may be unusual.
- **Mechanism claims remain open.** The effect comes from externally maintaining a value in closed-loop simulation. The direction and size of the ensuing change show causal influence under this intervention. They do not isolate a natural code for intentions, identify a minimal circuit, or establish that a normal trip requires this neuron. Keep the [negative short-swap result](13-steering.md) alongside the new test.

## Reproducibility boundary

The [saved audit](../../results/ant-hold/audit/replicate.json) binds the results file to its exact digest. This audit tests the computation on recorded data. It does not retrain the controller, redraw its weights or substitute a new set of test environments.

## Generalization check

The [full-circle sample](../../results/ant-hold/bearings/summary.json) retains the same signed definitions with respect to the new initial target direction. Neither signed rotation nor lateral displacement had an interval excluding zero here. Reduced progress remained positive on average. Stability was lower for that edit. This experiment supplies a warning against interpreting the moves as direction-invariant commands. It tests a distribution of goal bearings and new starts jointly, so it cannot identify a causal interaction with bearing alone. The [independent reconstruction](../../results/ant-hold/audit/bearings.json) includes every recorded arm.

## Movie selection and yaw sensitivity

[Selection and rendering](../../scripts/hold_movies.py) use the saved nearest-median starts. [Checksum verification](../../src/publication/hold_gallery.py) ties the motion shown to each row. Each camera follows a different body, so rely on the fixed-scale map for physical displacement. All illustrated single-unit trials recovered. Compare the [all-start arrival rates](../experiments/ant-hold/experiment.md) before extrapolating from them.

In the scatterplots, an unusually large yaw difference was visible in each sample. Recomputing the torso orientation from the archived quaternion revealed an inverted original torso on the [sector example](../../results/ant-hold/replicate/016.npz) and [full-circle example](../../results/ant-hold/bearings/022.npz). The printed sensitivity check was designed after observing this. It is descriptive, conditions on the baseline trajectory, and does not change any threshold or verdict.
