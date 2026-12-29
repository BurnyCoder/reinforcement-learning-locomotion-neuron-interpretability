# What changes when one Ant neuron is held for two seconds?

**Prospective follow-up.** The [original target-swap test](reviews/13-steering.md) has already finished. None of its candidates met the registered criteria. This is a new experiment on the same [frozen Farama policy](https://huggingface.co/BurnyCoder/GoalReachAnt). It does not replace that result. Its purpose is to find distinct, reproducible changes to the Ant's motion that can be inspected visually.

## Rationale

[Li et al., NeurIPS 2022, sections 3.2–3.4](https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf) hold selected neural outputs for an interval to influence robot kinematics. They use spectrograms and phase relationships to identify candidates. [Their code](https://github.com/metadriverse/policydissect) targets a different control setting. [Rush et al., section 2.8](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full) clamp activations to investigate the dynamics of a recurrent quadruped controller. In this small feedforward actor it is feasible to screen the actual effects of individual interventions across the entire network. Direct measurement also avoids inferring the direction of influence from a phase relationship.

The primary question here is whether three different units can change lateral travel, body rotation, and progress toward a target. Holding a scalar at a value that occurred naturally can still create an unusual combination of activations, particularly when maintained across a stride. This tests manipulability. It cannot alone justify a claim that the policy normally uses one neuron to represent a specific behavior. This distinction also applies to [Goodfire's neuron work](https://www.goodfire.com/research/neurons-as-an-interpretable-basis/) and [intervention pitfalls](https://arxiv.org/abs/2311.17030).

## Fixed setup

Use the original [MuJoCo implementation](../src/locomotion/ant.py), pretrained deterministic actions, original reset noise and a fixed destination 9 units from the starting torso. Draw the goal heading uniformly within 15 degrees of the world positive x axis. This limited sector permits a common camera and does not establish a direction-independent response. The body and goal are identical in all arms from a start. Do not use any existing test or reserved circuit start.

Use NumPy SeedSequence entropy `[20261229, 901, split, start, stream]`. Use split 0 for the screen, 1 for the replication, 2 for a later generalization check and 3 for smoke tests. Stream 0 seeds the body. Stream 1 supplies the target bearing. Streams 100 through 102 generate per-candidate matched random directions in arm order. Save generated reset seeds. Check for collisions with prior Ant resets. The additional generalization check uses a uniform full circle and the same distance. All primary claims are for the narrow sector.

Run four ordinary actions, then hold the output of one rectified hidden unit for 40 decisions (two simulated seconds at the [Ant timestep](https://gymnasium.farama.org/environments/mujoco/ant/)). Measure motion relative to the pose just before the hold. Release the edit and allow the untouched policy up to 80 more commands to recover. Stop on first arrival within 0.20 of the target. An early arrival retains its endpoint for a fixed-horizon contrast. Count every unhealthy step. Do not drop failures or unflattering trajectories.

## Discovery

For each of 16 fresh resets, evaluate all 1,024 neurons separately at three levels, zero, the weighted 99.5th percentile and the maximum in the [original Ant discovery sample](../results/ant-sb3/discovery/summary.json). The percentile is the first value reaching the nominated mass with equal total weight per trip. Keep constant units. Share identical deterministic trials for duplicate levels. These levels avoid negative values and test whether behavior changes even within the sampled scalar range. Record whether zero falls below the observed minimum. The screen only needs the intervention interval.

Measure these outcomes at the end of the hold.

- **Sideways travel** is horizontal displacement projected onto the leftward normal to the original target direction. Left is positive as viewed from above.
- **Torso rotation** is the cumulative change of the world angle of the torso's local x axis projected onto the ground. Unwrap successive angles. This follows the body, even when it travels sideways. It is not the direction of travel.
- **Lost progress** is the intact minus edited displacement along the original goal direction. A positive value means the intervention slowed or reversed travel along that axis.

Take differences from the unchanged control for each reset. For the first two outcomes, freeze the sign of the discovery mean so the predicted effect is positive. For lost progress keep the positive sign. For each outcome in that order, select the unused unit and level with the largest signed mean minus one across-reset standard deviation. First require a positive mean and an upright healthy torso on every screen reset. If there are no eligible choices, use the best available score and mark the selection as diagnostic. Break ties by lower layer, unit and then level index. Count a violation if the environment reports unhealthy or the local upward axis tilts past horizontal. Retain the full score surface, including weak effects and faults.

## Independent replication

Freeze code, activation levels, screen results, unit identities, controls and predicted signs before collecting 128 fresh starts. Include these comparisons for each candidate.

- Unedited, identical reinsertion, a single decision at the selected level, a half-strength hold and the full hold. A half-strength hold moves the current scalar halfway to the fixed value on each decision. Sham outputs and trajectories must match the unedited policy exactly.
- Eight other same-layer neurons with the closest discovery ranks of positive frequency and root mean square distance to the chosen level type, measured on the weighted discovery sample. Each gets the same type of clamp at its own level. Use average ranks and lower unit index to break ties.
- Eight fixed isotropic directions in the same layer per start and candidate. Draw independent standard Gaussian vectors and normalize each. At each step add the full clamp's signed scalar change for the same decision to that direction, even as the bodies diverge. Apply zero after the treated trial ends. Keep the requested norm, measure actual length, and report excursions beyond observed coordinate ranges. Record all interventions including ties, falls and zero edits.

Give each start equal weight. Average control draws within start. The primary evidence for each behavior consists of the signed full effect against the intact policy and the two signed advantages over peers and random directions. Report ordinary paired percentile 95% intervals and the one-sided 0.05/9 quantile across 10,000 resampled starts, using fresh bootstrap entropy `[20261229, 902, split]`. The denominator stays nine even if a candidate fails.

Require a simultaneous lower bound above 0.5 simulator units of sideways movement, 30 degrees of rotation or 0.8 units of lost progress, respectively. Also require both control advantages to have positive simultaneous lower bounds, at least 90% of starts upright and healthy through the hold, and a nondiagnostic screen selection. These are engineering thresholds for visible effects. A failure remains a failure even if its film looks striking. Inspect the complete matrix of effects. A unit may affect several behaviors. Avoid claims of selectivity or necessity. Report attainment within the limited observation window separately from the original full-task horizon. The full-circle check uses 64 additional paired starts with the unedited and full interventions and is exploratory.

## Video and negative controls

For each selected effect show the same three arms at the same simulation times, the unedited policy, first random direction and single-unit hold. Choose an illustrative replication start closest to the median signed effect, breaking ties by lower reset ID. The clip must identify the start, intervention, response value, hold interval, time scaling and whether a path ended. Include a common-scale map of actual positions. Use recorded MuJoCo positions and velocities for every rendered pose. Keep each video linked to its raw trajectory and the all-start estimate. A clip illustrates one example, never the statistical comparison. Do not filter by the appearance of the random control.

If these tests fail to reveal visible changes, a separately labeled exploratory higher-dose search can follow on new starts. Never relabel such an intervention as a naturally observed activation. Keep the original result, all selection criteria and all negative evidence.
