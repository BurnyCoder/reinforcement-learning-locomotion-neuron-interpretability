# Independent checks of sustained interventions

The [reconstructed contrasts](../../results/cpu-release/holds.json) agree with the archived means, paired intervals, applicable lower bounds and primary decisions. The **illustration tie rule** changes which recorded start to show for rightward travel, torso tilt and hip rotation. It changes no estimate. The tests use every eligible paired start, regardless of which start illustrates an outcome.

## What changed in the illustrations

For an even sample, the [median](https://numpy.org/doc/stable/reference/generated/numpy.median.html) lies halfway between the middle observations. Both are equally close. The [path protocol](../ant-clamp-protocol.md#video-and-negative-controls) and [posture protocol](../ant-posture-protocol.md#controls-and-decision-rule) give priority to the earliest reset.

The [original selector](../../src/sustained/design.py) rounded the midpoint in floating point before subtracting. [NumPy argmin](https://numpy.org/doc/stable/reference/generated/numpy.argmin.html) returns the first minimum only if the computed distances still tie. The [regression test](../../tests/test_recheck_holds.py) shows how adjacent floating point numbers can lose the tie. The new check compares the central order statistics directly.

The following pairs link the published start and the equally close start preferred by the protocol. The [computed record](../../results/cpu-release/holds.json) gives the indices as `published` and `protocol`, together with the central values for every Ant intervention.

- Rightward travel has a [published trajectory](../../results/ant-hold/replicate/035.npz) and an [earlier tied trajectory](../../results/ant-hold/replicate/031.npz).
- Torso tilt has a [published trajectory](../../results/ant-posture/replicate/107.npz) and an [earlier tied trajectory](../../results/ant-posture/replicate/095.npz).
- Hip rotation has a [published trajectory](../../results/ant-posture/replicate/040.npz) and an [earlier tied trajectory](../../results/ant-posture/replicate/018.npz).

Keep the films as examples of central effects. Do not infer that the accompanying random trajectory, time to arrival or any other secondary measure is typical. Those quantities did not select the example.

## Evidence and limits

Run `uv run --frozen python scripts/recheck_holds.py` from the repository root. The [script](../../scripts/recheck_holds.py) uses the raw archives and frozen choices, without importing the study's analysis code. It compares with the published summaries only after calculating each outcome. It writes the [JSON record](../../results/cpu-release/holds.json) and leaves the original experiments untouched.

| Protocol and data | What the independent calculation checks |
| --- | --- |
| [Ant paths](../ant-clamp-protocol.md) · [trials](../../results/ant-hold/) | Rebuild levels and peer lists from the [discovery sample](../../results/ant-sb3/discovery/sample.npz). Project recorded displacement onto the initial bearing and its normal. Unwrap the torso heading on retained paths. Rotation for unrecorded paths relies on stored arm measurements. All three primary outcomes passed. |
| [Ant posture](../ant-posture-protocol.md) · [trials](../../results/ant-posture/) | Rebuild peer lists and levels, then compose joint rotations from every archived hold pose using the [Gymnasium geometry](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). Check tips, torso, minimum clearance, tilt, inversion, hip angles and lateral motion. Peak clearance and inversion failed. The remaining primary comparisons passed. |
| [Foot and goal](../foot-goal-protocol.md) · [trials](../../results/foot-goal/bodies/) | Verify matched non-goal observations, unchanged sham commands and poses, then recompute the east and south effects, their difference and both control advantages. All bounds support the registered directions. The measured outcome is a height in world coordinates. Changes to the torso can contribute. |
| [PointMass](../point-hold-protocol.md) · [trials](../../results/point-hold/) | Recover the selected directions from screen positions. Project release displacements onto those directions. Calculate the angle between the mean shifts anew in every bootstrap sample. The joint test passed. |
| [Hopper](../hopper-hold-protocol.md) · [trials](../../results/hopper-hold/trips/) | Divide recorded displacement by scheduled time including time lost to falls. Check new falls and the first command difference for the secondary unit. Both primary candidates beat their control averages. This allows individual peers to outperform the candidates, as in the [individual comparison](../experiments/hopper-hold/experiment.md). |
| [MountainCar](../car-hold-protocol.md) · [trials](../../results/car-hold/) | Check recorded lengths and hits where full trajectories exist. Average the two recipients within each matched start. The positive delay relative to each comparator is descriptive because these same starts informed the follow-up. |

The [paired percentile bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) resamples starts, retaining all conditions from a start together. Peer and random columns compare with the mean across the corresponding panel. In the [record](../../results/cpu-release/holds.json), ordered contrast lists use unchanged, peer and random controls in that order. PointMass appends the angle after both sets of comparisons. The full-circle Ant data only permit comparison with the unchanged policy.

The adjusted bounds are approximate within each registered family. They offer no study-wide error guarantee, and they condition on the trained weights and selected candidates. Repeated starts cannot show how a different training seed would behave. These checks cover saved trajectories and arm measurements. They cannot establish that the exact training procedure or candidate search would reproduce the same controller on a new run.
