<!-- run-record -->
# BipedalWalker · Neuron study complete

[Checkpoint](https://huggingface.co/sb3/ppo-BipedalWalker-v3/tree/6f273ce3c816ae9331520c2eb2590e486f2bf7a3) · [Raw records](../../../results/transfer/walker/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 24 → 64 → 64 → 4 from input to motor. The archive records 5,046,272 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 38,942 decisions, 4,984,576 hidden values and 155,768 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 1216.9 | 287.45 | 0 | 0 |
| zero | 32 | 0/32 | 118.6 | -91.95 | 32 | 0 |
| random | 32 | 0/32 | 599.2 | -97.96 | 21 | 11 |
| discovery | 256 | 255/256 | 1207.6 | 287.12 | 1 | 0 |
| validation | 128 | 127/128 | 1208.9 | 285.53 | 1 | 0 |
| test | 256 | 255/256 | 1208.4 | 287.57 | 1 | 0 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 835,134 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 21.82% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.69286 | 0.63618 | 0.05669 | 0.05525 | 0.05812 |
| Depth 2 | 0.59158 | 0.53232 | 0.05926 | 0.05591 | 0.06213 |
| Depth 4 | 0.75163 | 0.70378 | 0.04785 | 0.04570 | 0.04980 |
| Linear | 0.80575 | 0.80575 | -0.00000 | -0.00000 | 0.00000 |
| Formula | 0.60297 | 0.57370 | 0.02927 | 0.02359 | 0.03439 |
| Mean | 0.00000 | -0.00000 | 0.00000 | -0.00000 | 0.00000 |

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 76 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 52.3% for a known rule, 50.8% for its reversal and 53.1% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 51.06% | 51.27% | -0.21% | -0.71% | 0.10% | 51.06% |
| Rotated | 50.46% | 50.28% | 0.18% | -0.05% | 0.51% | 50.46% |

The native description advantage is inconclusive. Gemma produced 9 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 7 was selected in discovery. Mean projected command change was +0.094815 (+0.07283 to +0.11627). Its advantage over same-layer peers was +0.085134 (+0.064165 to +0.10566), and over equal-length random directions +0.08263 (+0.061871 to +0.10329). The rule's sign accuracy gain over shuffling was +0.1857 (+0.11246 to +0.25704). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 1142.3203 | 0.9922 | 0.0078 |
| peers | 0.0097 | 0.0955 | 1148.6919 | 0.9976 | 0.0024 |
| swap | 0.0948 | 0.1279 | 1149.0195 | 0.9922 | 0.0078 |
| random | 0.0122 | 0.0693 | 1147.0547 | 0.9937 | 0.0063 |
| mean | 0.0391 | 0.0868 | 1141.2344 | 0.9844 | 0.0156 |
| zero | 0.0344 | 0.0917 | 1151.0234 | 0.9922 | 0.0078 |
| held mean | 0.0391 | 0.0868 | 1169.3242 | 0.9453 | 0.0547 |
| held zero | 0.0344 | 0.0917 | 1203.7031 | 0.9805 | 0.0195 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Contact changes are differences in fractions. Offsets measure lower-leg body positions relative to the hull along x. They do not measure where the foot touched the ground. Matching uses the early gait only.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +0.0031599 (+0.00014943 to +0.0061913) | +0.00065337 (-0.0013231 to +0.00273) |
| Leg 1 contact | +0.0039062 (-0.011719 to +0.023438) | +0 (-0.0087891 to +0.0083008) |
| Leg 2 contact | +0 (-0.015625 to +0.015625) | +0.0014648 (-0.0078125 to +0.010742) |
| Leg 1 offset | -0.0021142 (-0.0045375 to +0.00019715) | -0.00042003 (-0.0014672 to +0.00060887) |
| Leg 2 offset | +0.0024851 (-0.0016967 to +0.0071988) | +0.0012458 (-9.6253e-05 to +0.0027221) |

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +6.6992 (-2.1806 to +16.336), held zero +61.383 (+48.09 to +74.161), held mean +27.004 (+9.2612 to +42.274). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 2.73% for a swap and 97.80% for a matched random perturbation.

Layer 1, unit 0 was selected in discovery. Mean projected command change was +0.28026 (+0.24239 to +0.31875). Its advantage over same-layer peers was +0.2181 (+0.18331 to +0.25388), and over equal-length random directions +0.26666 (+0.23042 to +0.30356). The rule's sign accuracy gain over shuffling was +0.37762 (+0.33328 to +0.41809). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 1142.3203 | 0.9922 | 0.0078 |
| peers | 0.0622 | 0.0857 | 1147.0146 | 0.9917 | 0.0083 |
| swap | 0.2803 | 0.2186 | 1147.1289 | 0.9961 | 0.0039 |
| random | 0.0136 | 0.0984 | 1148.4648 | 0.9922 | 0.0078 |
| mean | 0.1140 | 0.1420 | 1145.0039 | 0.9883 | 0.0117 |
| zero | 0.1215 | 0.1451 | 1145.9883 | 0.9883 | 0.0117 |
| held mean | 0.1140 | 0.1420 | 1207.7930 | 0.9844 | 0.0156 |
| held zero | 0.1215 | 0.1451 | 1217.7539 | 0.9766 | 0.0234 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Contact changes are differences in fractions. Offsets measure lower-leg body positions relative to the hull along x. They do not measure where the foot touched the ground. Matching uses the early gait only.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | -0.0011544 (-0.0053884 to +0.0031221) | -0.0013305 (-0.0031851 to +0.00051903) |
| Leg 1 contact | -0.011719 (-0.03125 to +0.0078125) | -0.00048828 (-0.013184 to +0.01123) |
| Leg 2 contact | +0.0078125 (-0.011719 to +0.03125) | +0.0014648 (-0.01123 to +0.013684) |
| Leg 1 offset | -0.013467 (-0.018149 to -0.0092816) | -0.0013787 (-0.0030616 to +0.00015776) |
| Leg 2 offset | +0.012688 (+0.0083085 to +0.01782) | +0.0040768 (+0.0018982 to +0.0064667) |

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +4.8086 (-5.3829 to +14.492), held zero +75.434 (+55.394 to +92.785), held mean +65.473 (+49.023 to +80.313). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 98.58% for a matched random perturbation.
<!-- end-run-record -->
