<!-- run-record -->
# PointMass · Neuron study complete

[Checkpoint](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0/tree/6e0c4d931208fa66bff14ae1a24aaab30092df7e) · [Raw records](../../../results/transfer/pointmass/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released DDPG controller has widths 4 → 300 → 200 → 2 from input to motor. The archive records 1,000,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.7.0 reference comparison covered 32,000 decisions, 16,000,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 1000.0 | 886.47 | 0 | 32 |
| zero | 32 | 0/32 | 1000.0 | 18.59 | 0 | 32 |
| random | 32 | 1/32 | 1000.0 | 21.29 | 0 | 32 |
| discovery | 256 | 256/256 | 1000.0 | 879.47 | 0 | 256 |
| validation | 128 | 128/128 | 1000.0 | 882.24 | 0 | 128 |
| test | 256 | 256/256 | 1000.0 | 886.09 | 0 | 256 |

| Phase or arm | Arrivals | First entry | Occupancy | Closest | Crossed |
| --- | ---: | ---: | ---: | ---: | ---: |
| pilot | 32/32 | 131.5 | 88.1% | 0.00196 | 62.5% |
| zero | 0/32 | — | 0.0% | 0.22169 | 0.0% |
| random | 1/32 | 129.0 | 1.7% | 0.19700 | 3.1% |
| discovery | 256/256 | 127.5 | 87.4% | 0.00263 | 75.4% |
| validation | 128/128 | 131.0 | 87.6% | 0.00298 | 76.6% |
| test | 256/256 | 119.5 | 88.0% | 0.00280 | 69.5% |

First entry is the median decision among trips that reached the target, including entries at reset. Occupancy averages each trip's fraction of post-command states inside the target. Closest averages minimum distance to the center, including reset. Crossed is the fraction entering the opposite half-plane relative to the starting radius. A lateral detour can cross that plane without ever entering the target.

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +0.96875 (+0.90625 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.08% to 16.22%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 736,000 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. The recorded physical states also reproduce the observations, proximity, control penalty and reward at each step. Arrival includes reset. Occupancy counts only states after commands, so a brief crossing need not imply staying inside.

In the intact pilot, 3.51% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.89e-08.

Discovery yielded 279 varying and 221 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.72180 | 0.71802 | 0.00378 | -0.00082 | 0.00846 |
| Depth 2 | 0.67077 | 0.63746 | 0.03331 | 0.02635 | 0.04106 |
| Depth 4 | 0.74004 | 0.74828 | -0.00823 | -0.01259 | -0.00345 |
| Linear | 0.63996 | 0.63996 | 0.00000 | -0.00000 | 0.00000 |
| Formula | 0.71585 | 0.74170 | -0.02584 | -0.03461 | -0.01717 |
| Mean | 0.00000 | 0.00000 | -0.00000 | -0.00000 | 0.00000 |

Qwen provided 1000 descriptions with all required fields in 1000 requests, including the control panel. 66 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 60.9% for a known rule, 49.2% for its reversal and 51.6% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 50.30% | 50.05% | 0.25% | 0.02% | 0.52% | 50.78% |
| Rotated | 50.29% | 50.05% | 0.24% | -0.03% | 0.53% | 50.52% |

The native description advantage is inconclusive. Gemma produced 155 distinct sequences over 500 native targets. Untied accuracy excludes exact activation ties.

At the precision shown to the reader, 9 of 32 pairs had equal numeric inputs. In 3 of those pairs, even the printed field values were identical. Those identical inputs carried 1,266 unequal response labels across the native and rotated targets. The other numeric ties differed only in the signs of rounded zeros. The registered score includes all pairs.

A post hoc check kept the 23 numerically distinct pairs and the original reassignments. Native accuracy was 49.948% versus 49.854% after reassignment. The reader still failed its separate known-answer check. This subset cannot establish explanation quality.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 7 was selected in discovery. Mean projected command change was +0.010035 (-0.0080234 to +0.027528). Its advantage over same-layer peers was +0.013476 (-0.0043243 to +0.030837), and over equal-length random directions +0.0085724 (-0.0097616 to +0.02634). The rule's sign accuracy gain over shuffling was +0.00085938 (+0 to +0.0017578). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 797.4883 | 1.0000 | 0.0000 |
| peers | -0.0034 | 0.0052 | 797.4883 | 1.0000 | 0.0000 |
| swap | 0.0100 | 0.0420 | 797.4883 | 1.0000 | 0.0000 |
| random | 0.0015 | 0.0210 | 797.4883 | 1.0000 | 0.0000 |
| mean | 0.0051 | 0.0361 | 797.4883 | 1.0000 | 0.0000 |
| zero | 0.0308 | 0.5003 | 797.4883 | 1.0000 | 0.0000 |
| held mean | 0.0051 | 0.0361 | 797.4883 | 1.0000 | 0.0000 |
| held zero | 0.0308 | 0.5003 | 797.4883 | 1.0000 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Positive radial speed means moving away from the target. At its exact center the radial term is set to zero.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | -6.0282e-06 (-1.2861e-05 to +4.9893e-07) | -2.8458e-06 (-1.6003e-05 to +9.9009e-06) |
| Target distance | -7.0912e-06 (-1.1834e-05 to -2.7156e-06) | +2.581e-08 (-9.3201e-07 to +9.8224e-07) |
| Outward speed | -6.8547e-06 (-3.9274e-05 to +2.4223e-05) | -3.9753e-06 (-1.4271e-05 to +5.6311e-06) |

| Arm | Occupancy | Closest | Crossed |
| --- | ---: | ---: | ---: |
| original | 100.00% | 0.006072 | 4.69% |
| peers | 100.00% | 0.006071 | 4.69% |
| swap | 100.00% | 0.006067 | 4.69% |
| random | 100.00% | 0.006071 | 4.69% |
| mean | 100.00% | 0.006064 | 4.69% |
| zero | 100.00% | 0.006090 | 4.69% |
| held mean | 100.00% | 0.005653 | 6.25% |
| held zero | 1.81% | 0.006575 | 12.11% |

The simulator runs to a fixed horizon. The remaining step count is therefore fixed by the chosen visit. Here occupancy, closest distance and crossing use only post-edit states. Crossing uses the radius at the visit. Paired occupancy changes relative to the original, in fractions of the remaining trip, were swap +0 (+0 to +0), held zero -0.98188 (-0.98219 to -0.98158), held mean +0 (+0 to +0).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 100.00% for a matched random perturbation.

Layer 1, unit 132 was selected in discovery. Mean projected command change was +0.02904 (+0.016944 to +0.041658). Its advantage over same-layer peers was +0.023235 (+0.010298 to +0.03633), and over equal-length random directions +0.028378 (+0.01621 to +0.041202). The rule's sign accuracy gain over shuffling was +0.00070313 (+0.00019531 to +0.00125). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 797.4883 | 1.0000 | 0.0000 |
| peers | 0.0058 | 0.0315 | 797.4883 | 1.0000 | 0.0000 |
| swap | 0.0290 | 0.0373 | 797.4883 | 1.0000 | 0.0000 |
| random | 0.0007 | 0.0396 | 797.4883 | 1.0000 | 0.0000 |
| mean | 0.0146 | 0.0874 | 797.4883 | 1.0000 | 0.0000 |
| zero | 0.0168 | 0.1575 | 797.4883 | 1.0000 | 0.0000 |
| held mean | 0.0146 | 0.0874 | 797.4883 | 1.0000 | 0.0000 |
| held zero | 0.0168 | 0.1575 | 797.4883 | 1.0000 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Positive radial speed means moving away from the target. At its exact center the radial term is set to zero.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +3.2627e-07 (-3.5173e-06 to +3.2408e-06) | -8.1588e-06 (-2.507e-05 to +9.1785e-06) |
| Target distance | -5.9655e-06 (-9.5074e-06 to -2.7742e-06) | -2.4469e-07 (-1.886e-06 to +1.4801e-06) |
| Outward speed | -6.3101e-05 (-9.9557e-05 to -3.1495e-05) | -6.4245e-07 (-1.5084e-05 to +1.4103e-05) |

| Arm | Occupancy | Closest | Crossed |
| --- | ---: | ---: | ---: |
| original | 100.00% | 0.006072 | 4.69% |
| peers | 100.00% | 0.006073 | 4.69% |
| swap | 100.00% | 0.006065 | 4.69% |
| random | 100.00% | 0.006070 | 4.69% |
| mean | 100.00% | 0.006063 | 4.69% |
| zero | 100.00% | 0.006059 | 4.69% |
| held mean | 100.00% | 0.005937 | 3.52% |
| held zero | 100.00% | 0.006349 | 11.72% |

The simulator runs to a fixed horizon. The remaining step count is therefore fixed by the chosen visit. Here occupancy, closest distance and crossing use only post-edit states. Crossing uses the radius at the visit. Paired occupancy changes relative to the original, in fractions of the remaining trip, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 100.00% for a matched random perturbation.
<!-- end-run-record -->
