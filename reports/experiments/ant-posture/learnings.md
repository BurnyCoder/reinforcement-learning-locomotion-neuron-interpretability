# What the posture checks taught us

[Analytical geometry](../../../src/posture/geometry.py) is fast enough to screen every hidden unit. It is also easy to assign the wrong sign to a leg. Testing random body rotations against the actual [Ant XML](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml) uncovered an error in the original derivation before the pilot. The [review](../../reviews/23-ant-posture.md) records the correction.

The [pilot](experiment.md) checks geometry and exact identity reinsertion. These are prerequisites for interpreting subsequent movement, with no evidence yet from the pilot itself about a useful steering effect.

The [new screen](../../../results/ant-posture/screen/summary.json) left both clearance and inversion as weak leads. Keeping them protects against hiding negatives. The two extrapolated interventions are interpretable as tests of sensitivity outside the measured scalar support. The [frozen selection](../../../results/ant-posture/freeze.json) cannot establish replication.
