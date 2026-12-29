# Review of the PointMass controller

## Before replay

Use the [saved DDPG controller](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0/tree/6e0c4d931208fa66bff14ae1a24aaab30092df7e). The [archived inputs](../controller-sources.md) and [PointMass adapter](../../src/transfer/tasks.py) map position and then velocity to the deterministic policy. The [environment](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py) distinguishes fixed and randomized motor directions. The original task uses the easy setting. The target lies at the origin and the [physical model](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml) places both centers at the same height. A visit is a distance at most the target radius. It can happen on reset. The simulator continues to the horizon. Occupancy is the fraction of post-command observations inside the target.

The [reward](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py#L106-L115) is a product of proximity and a control penalty. Let `d` be the distance after the command, `r` the target radius, `z = max(d - r, 0) / r`, and `u` the bounded command. By the [Gaussian and quadratic tolerance definitions](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/utils/rewards.py), that product is `exp(log(0.1) z²) (1 − mean(u²) / 5)`. The [offline check](../../src/publication/transfer_audit.py) recomputes it for every transition. A [deliberate test](../../tests/test_transfer_audit.py) exchanges two rewards while leaving their sum unchanged. That passed the earlier total-only check. The new check must reject it and also reject reordered observations.

The open-loop pilot replays all actions and checks all stored states. The offline calculation tests consistency between states, rewards, observations, and goal events. A common error in both uses of the same physics engine could still survive. Neither check establishes historical identity to the training machine. Comparing the release with zero and uniform actions probes whether reaching the target requires useful feedback under these resets. A random action can enter and leave. Inspect occupancy and reward separately.

## Intact pilot

All [pilot trips](../../results/transfer/pointmass/pilot/summary.json) entered the target after reset. Every roll-out ran to the fixed time limit. The high occupancy is compatible with remaining nearby, although first entry alone cannot distinguish that from leaving immediately. The scale of the smooth return need not equal a count of visits, as it includes proximity outside the target and a control penalty inside it.

The deterministic [reference comparison](../experiments/pointmass/experiment.md) was exact for hidden responses, inputs, pre-squash outputs and both bounded motors. The [independent audit](../../results/transfer/pointmass/audit/pilot.json) also passed. Evaluating the bounding transform separately in double precision produced a tiny discrepancy within tolerance. The pilot alone establishes neither an advantage over controls nor a neuron-level mechanism.

## Pilot controls

The [controls](../../results/transfer/pointmass/controls/summary.json) used the same pilot starts. Zero action never entered the target. Uniform action reached it on one start. The median time to first entry for random actions therefore describes a single lucky trip. Compare the fraction of all starts reaching the target and the mean fraction of time inside, both of which strongly favor this controller. The positive return for zero action despite no arrival follows from nonzero proximity reward just outside the target.

The [offline calculation](../../results/transfer/pointmass/audit/controls.json) also passed. All paired differences against zero action are identical on this pilot. A bootstrap interval computed on those data has zero width. The [marginal exact intervals](../experiments/pointmass/experiment.md) document that future performance is still uncertain. Neither comparison establishes optimality or contrasts training algorithms.

## Trajectory publication

The first [Hub commit](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability/commit/1f324b50392a36cd0a909d00372e538ddcd1c23d) skipped the discovery ZIP under the repository-wide ignore rule. The independent remote digest check in [the publisher](../../scripts/traces.py) caught the missing file. The [Git exclusions](https://git-scm.com/docs/gitignore#_pattern_format) now have narrow exceptions under the Hub's top-level archives directory for the three split names and a fixed-length digest suffix. Local caches, checkpoints and unrelated archives remain excluded. All [GitHub assets](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/releases/tag/transfer-traces-v1) and [Hub files](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability/tree/main/archives) still have to pass the same checks before a receipt is issued. No observations, fits or thresholds changed.

## Before writing descriptions

The [discovery](../../results/transfer/pointmass/audit/discovery.json) and [validation](../../results/transfer/pointmass/audit/validation.json) archives passed the same stepwise observation and reward reconstruction as the pilot. All trajectories ran to the time cap, so high entry fractions are compatible with different amounts of time spent inside the goal. The [rule inventory](../../results/transfer/pointmass/rules/summary.json) contains many responses that were constant on the discovery sample. Retain them in the explanation inventory and the error numerator. They do not establish that each coordinate is constant for all possible states.

Every discovery start supported a [matched-state comparison](../../results/transfer/pointmass/edits/discovery/summary.json). The selected motor contrasts are discovery statistics. The later [held-direction experiment](../point-hold-protocol.md) selects on physical displacement after sustained intervention using a different start stream. Both candidate lists remain reportable regardless of overlap.

## Signed validation pairs

The [failed full-sample design](../../results/transfer/pointmass/validation/calibration-design.json) was detected before any PointMass reader answer. Both position pairs printed identically and both velocities printed as signed zeros. Treating opposite signs on a displayed zero as a numerical ordering would be a measurement error. [Amendment 02](../amendment-02.md) fixes the early part of every validation trip as the source for this synthetic check. The original balanced generator then succeeds on all fields. The new input distribution can change difficulty, so performance must be described as conditional on this window. A separate [test](../../tests/test_pointmass_calibration.py) rejects indistinguishable pairs. The test split is still closed.

## After calibration, before the test split

The [revised validation log](../../results/transfer/pointmass/language/calibrate/calibration.json) preserves the signed tests and responses. Reconstructing the compared states at displayed precision gave distinct values and identical labels under each rule, balanced within each panel. Reversing the rule changed only a minority of the reader's choices. Accuracy under the correct rule improved over the two controls but still failed the calibration criterion. Preserve that failure for the language result. The [freeze](../../results/transfer/pointmass/freeze.json) binds the amendment and both model identities along with the choices and prompts.

## Held-out checkpoint behavior

The [independent test replay](../../results/transfer/pointmass/audit/test.json) rechecked the state observations, commanded range, goal criterion, simulator reward and full trajectory digests against the [test summary](../../results/transfer/pointmass/test/summary.json). Occupancy after first arrival matters here because episodes run to their time limit. A return to the center late in a trip can hide a substantial transient displacement. In the [separate direction experiment](22-point-holds.md), measure the shift at release and again after recovery.

## Command interventions

The [independent reconstruction](../../results/transfer/pointmass/audit/edits.json) recovered the discovery selection, the assigned control sets, the matched test states and the [command contrasts](../../results/transfer/pointmass/edits/test/summary.json). The first candidate did not establish a positive shift along the donor direction. The later candidate's command effect and both comparison intervals were positive. These intervals are descriptive. A change to the command has a different interpretation from the sustained direction intervention on separate units. Reaching the goal at some point in a long episode is insensitive to many of these changes. Neither candidate establishes a reliable speed benefit over the next few steps.

## Sensitivity to the prediction rule

The [primary comparison](../../results/transfer/pointmass/score/summary.json) and its independent resampling audit give an overall interval spanning zero. Separate layers differ in sign. The [archived losses](../../results/transfer/pointmass/score/comparison.npz) also show a native advantage at depth two, a reversal at depth four and a reversal for the symbolic family. These secondary results use fewer rotations. A favorable setting cannot replace the original depth-three criterion. Linear and mean comparisons agree across bases to numerical precision. Both the stationary portion of each trajectory and the approach contribute to these means.

## Completed blind panel

The [scored panel](../../results/transfer/pointmass/language/summary.json) and [independent replay](../../results/transfer/pointmass/audit/reader.json) agree. Native accuracy is close to chance, with a small positive difference over shuffled descriptions. Its interval excludes zero by a narrow margin. The difference between native and rotated gains is unresolved. The [validation reader](../../results/transfer/pointmass/language/calibrate/calibration.json) failed the prespecified exact-rule requirement, so the numerical gain cannot establish that the written rules were understood. High tie frequency and a preference for the first choice further limit that interpretation. The later [field check](../field-protocol.md) is retrospective for this controller.
