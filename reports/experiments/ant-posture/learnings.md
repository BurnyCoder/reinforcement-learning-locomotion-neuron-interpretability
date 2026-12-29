# What the posture checks taught us

[Analytical geometry](../../../src/posture/geometry.py) is fast enough to screen every hidden unit. It is also easy to assign the wrong sign to a leg. Testing random body rotations against the actual [Ant XML](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml) uncovered an error in the original derivation before the pilot. The [review](../../reviews/23-ant-posture.md) records the correction.

The [pilot](experiment.md) checks geometry and exact identity reinsertion. These are prerequisites for interpreting subsequent movement, with no evidence yet from the pilot itself about a useful steering effect.

The [new screen](../../../results/ant-posture/screen/summary.json) left both clearance and inversion as weak leads. Keeping them protects against hiding negatives. The two extrapolated interventions are interpretable as tests of sensitivity outside the measured scalar support. The [frozen selection](../../../results/ant-posture/freeze.json) cannot establish replication.

[Replication](experiment.md) separated changes in specific limbs from clearance. Elevating a foot is compatible with a lower peak height of the lowest surface. The two artificial levels above the measured range test the controller's sensitivity to large changes. We have no evidence the controller produces them naturally. The lower stance and hip change transferred most clearly to [new bearings](../../../results/ant-posture/bearings/summary.json), yet each intervention changed several aspects of movement. Independent evidence for one dedicated function per neuron remains absent.
