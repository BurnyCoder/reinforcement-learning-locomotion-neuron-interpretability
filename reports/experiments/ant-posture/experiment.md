<!-- run-record -->
# Ant posture and leg motion

[Protocol](../../ant-posture-protocol.md) · [Raw records](../../../results/ant-posture/) · [Reproduction](../../../docs/ant-posture.md) · [Review](../../reviews/23-ant-posture.md)

One leftward lead came from the earlier Ant screen. The other comparisons use a new screen. We exclude each of the three previously illustrated units. Torso tilt, the height of one foot and the clearance of the entire robot are separate quantities. Inversion is an adverse outcome.

On 2 new pilot starts, identity reinsertion in each of 4 hidden layers left the full motor sequence and trajectory unchanged. The largest absolute discrepancy between analytic kinematics and MuJoCo pose transformations was 5.55e-16.

The new screen included 65,536 start, unit and level combinations. 91.0% stayed healthy and upright. Identical levels shared a trajectory. Activation values marked above or below were outside the observed scalar range. The signed discovery mean and sample standard deviation describe the selection data only.

| Outcome | Unit | Level | Value | Mean | SD | Upright and healthy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | L2 U41 | maximum | 34.775 | +1.261 | 0.788 | 93.8% |
| Foot 1 lift | L1 U165 | twice maximum | 24.617 above | +0.156 | 0.070 | 100.0% |
| Lower torso | L1 U229 | maximum | 26.176 | +0.206 | 0.045 | 100.0% |
| X axis up | L2 U250 | twice maximum | 24.203 above | +12.945 | 5.127 | 100.0% |
| Peak clearance | L2 U182 | 99.5th percentile | 8.329 | +0.038 | 0.057 | 100.0% |
| Hip 1 negative | L2 U104 | maximum | 26.284 | +46.021 | 4.481 | 100.0% |
| Time inverted | L0 U21 | maximum | 2.601 | +0.002 | 0.006 | 93.8% |
<!-- end-run-record -->
