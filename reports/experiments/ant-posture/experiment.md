<!-- run-record -->
# Ant posture and leg motion

[Protocol](../../ant-posture-protocol.md) · [Raw records](../../../results/ant-posture/) · [Reproduction](../../../docs/ant-posture.md) · [Review](../../reviews/23-ant-posture.md)

The two central effects are equally close to the exact median. Rounding the midpoint favored a later reset in the following clips. ant-lean filmed 107, protocol 095. ant-hip filmed 040, protocol 018. The films are preserved. All starts contribute to the estimates.

One leftward lead came from the earlier Ant screen. The other comparisons use a new screen. We exclude each of the three previously illustrated units. Torso tilt, the height of one foot and the clearance of the entire robot are separate quantities. Inversion is an adverse outcome.

On 2 new pilot starts, identity reinsertion in each of 4 hidden layers left the full motor sequence and trajectory unchanged. The largest absolute discrepancy between analytic kinematics and MuJoCo pose transformations was 5.55e-16.

The new screen included 65,536 start, unit and level combinations. 91.0% stayed healthy and upright. Identical levels shared a trajectory. Above and below refer to the scalar range in the discovery sample. Full trips can have larger peaks. The signed discovery mean and sample standard deviation describe the selection data only.

| Outcome | Unit | Level | Value | Mean | SD | Upright and healthy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | L2 U41 | maximum | 34.775 | +1.261 | 0.788 | 93.8% |
| Foot 1 lift | L1 U165 | twice maximum | 24.617 above | +0.156 | 0.070 | 100.0% |
| Lower torso | L1 U229 | maximum | 26.176 | +0.206 | 0.045 | 100.0% |
| X axis up | L2 U250 | twice maximum | 24.203 above | +12.945 | 5.127 | 100.0% |
| Peak clearance | L2 U182 | 99.5th percentile | 8.329 | +0.038 | 0.057 | 100.0% |
| Hip 1 negative | L2 U104 | maximum | 26.284 | +46.021 | 4.481 | 100.0% |
| Time inverted | L0 U21 | maximum | 2.601 | +0.002 | 0.006 | 93.8% |

Of 7 distinct additional neurons, 5 cleared all their gates on 128 fresh paired starts with target directions within 15 degrees of +x. We recorded 141 arms per start. Positive means change in the specified direction. The left shift, clearance, foot lift and change in torso height use simulator units. Tilt and hip angle use degrees. Inversion is the fraction of decision poses with the local up axis pointing below horizontal. It is an adverse change. Arrival includes recovery.

| Outcome | Mean change | 95% low | 95% high | Upright and healthy | Arrived | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | +1.431 | +1.296 | +1.569 | 97.7% | 96.1% | Yes |
| Foot 1 lift | +0.164 | +0.141 | +0.187 | 93.0% | 79.7% | Yes |
| Lower torso | +0.224 | +0.215 | +0.233 | 100.0% | 93.8% | Yes |
| X axis up | +15.110 | +13.854 | +16.387 | 94.5% | 93.8% | Yes |
| Peak clearance | -0.004 | -0.029 | +0.021 | 89.1% | 96.9% | No |
| Hip 1 negative | +43.887 | +42.612 | +45.061 | 100.0% | 93.8% | Yes |
| Time inverted | -0.017 | -0.035 | -0.003 | 94.5% | 97.7% | No |

One-sided lower bounds use 10,000 paired whole-start draws and a tail of 0.05 divided by 21. The first must exceed the specified cutoff. The other two must exceed zero. A positive result also requires the stability rule for all measures except inversion. Separate 95% intervals are descriptive. All results concern one policy and one simulator.

| Outcome | Cutoff | vs original | vs peers | vs random | Positive starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | 0.500 | +1.233 | +1.107 | +1.150 | 96.9% |
| Foot 1 lift | 0.090 | +0.131 | +0.132 | +0.183 | 92.2% |
| Lower torso | 0.060 | +0.211 | +0.131 | +0.166 | 100.0% |
| X axis up | 9.000 | +13.387 | +13.154 | +13.353 | 98.4% |
| Peak clearance | 0.045 | -0.040 | -0.003 | -0.017 | 48.4% |
| Hip 1 negative | 15.000 | +42.092 | +34.778 | +35.267 | 100.0% |
| Time inverted | 0.200 | -0.045 | -0.016 | -0.022 | 0.0% |

### Intervention dose and other changes

The entries below are mean changes relative to the original. A pulse affects one decision. The halfway intervention moves the current scalar halfway to its assigned value each time. Peer and random entries average their eight draws within start. The random comparison uses the signed change from the full edit in a fixed Gaussian direction.

| Outcome | Identity | Pulse | Half | Full | Peer | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | +0.000 | -0.059 | +0.607 | +1.431 | +0.177 | +0.112 |
| Foot 1 lift | +0.000 | +0.015 | +0.061 | +0.164 | +0.007 | -0.048 |
| Lower torso | +0.000 | +0.017 | +0.210 | +0.224 | +0.087 | +0.047 |
| X axis up | +0.000 | +0.891 | +4.875 | +15.110 | +0.647 | +0.310 |
| Peak clearance | +0.000 | -0.016 | +0.000 | -0.004 | -0.025 | -0.012 |
| Hip 1 negative | +0.000 | -0.597 | +20.750 | +43.887 | +8.312 | +6.817 |
| Time inverted | +0.000 | -0.004 | -0.017 | -0.017 | -0.009 | -0.008 |

Mean change for each of the seven measures under each full intervention. Read down a column. Measurement units differ, so magnitudes across columns are not comparable. Multiple nonzero effects limit functional interpretation.

| Unit | Left | Foot | Lower | Lean | Clear | Hip | Invert |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L2 U41 | +1.431 | +0.079 | +0.007 | +3.777 | -0.089 | +12.342 | -0.017 |
| L1 U165 | +0.458 | +0.164 | +0.000 | +11.551 | -0.159 | -11.336 | -0.002 |
| L1 U229 | +0.036 | -0.283 | +0.224 | -1.809 | -0.238 | +27.437 | -0.017 |
| L2 U250 | +0.209 | +0.093 | +0.075 | +15.110 | -0.166 | +16.525 | -0.009 |
| L2 U182 | +0.109 | -0.006 | +0.003 | -0.097 | -0.004 | -7.577 | -0.011 |
| L2 U104 | +0.079 | -0.273 | +0.221 | -1.461 | -0.239 | +43.887 | -0.017 |
| L0 U21 | -0.126 | -0.019 | +0.021 | -0.741 | -0.033 | +0.857 | -0.017 |

Support measures the mean fraction of edited steps where any coordinate in the selected layer lies outside its sampled discovery range. It can be high even for an intervention within the selected scalar's range. Matching length cannot ensure typical neural activity. Dose is the mean across trips of the root mean square activation change during the actual hold.

| Outcome | Identity | Full | Peer | Random | Full dose |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | 6.7% | 4.5% | 8.2% | 100.0% | 34.771 |
| Foot 1 lift | 9.7% | 100.0% | 100.0% | 100.0% | 20.272 |
| Lower torso | 9.7% | 0.5% | 9.9% | 100.0% | 26.176 |
| X axis up | 6.7% | 100.0% | 100.0% | 100.0% | 22.908 |
| Peak clearance | 6.7% | 4.6% | 5.0% | 100.0% | 8.239 |
| Hip 1 negative | 6.7% | 0.3% | 9.8% | 100.0% | 26.282 |
| Time inverted | 7.4% | 5.3% | 6.6% | 100.0% | 2.587 |

Exploratory generalization to 64 starts with bearings across the entire circle. The goal distance and hold levels stay fixed. These checks use the original and the seven full interventions. The screen and replication decision do not use these results.

| Outcome | Mean change | 95% low | 95% high | Upright and healthy | Arrived |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leftward shift | +0.025 | -0.306 | +0.360 | 84.4% | 90.6% |
| Foot 1 lift | -0.004 | -0.048 | +0.042 | 89.1% | 82.8% |
| Lower torso | +0.192 | +0.171 | +0.214 | 98.4% | 84.4% |
| X axis up | +5.856 | +3.289 | +8.324 | 93.8% | 96.9% |
| Peak clearance | -0.034 | -0.078 | +0.010 | 90.6% | 96.9% |
| Hip 1 negative | +39.743 | +37.020 | +42.459 | 98.4% | 93.8% |
| Time inverted | -0.010 | -0.030 | +0.000 | 92.2% | 96.9% |

The lowered torso and hip change retained clear effects across directions. The tilt weakened. The intervals for foot height and lateral travel crossed zero. These averages can mask effects of opposite sign at different bearings. The increase in one foot's height near the tested direction came with lower peak clearance of the whole body. The hip intervention also lowered the torso. Assigning each neuron a unique purpose would go beyond these measurements.

Independent replay measured 721,920 positions, including any repeated endpoints, across 18,048 arms. The maximum absolute difference in the physical summaries was 6.13e-14. The audit recomputed the paired bounds directly from the resampled starts.
<!-- end-run-record -->
