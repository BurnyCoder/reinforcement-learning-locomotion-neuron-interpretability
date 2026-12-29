<!-- run-record -->
# MountainCar ARS · Neuron study complete

[Checkpoint](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/tree/b073bb92555e8d2c32ab2b0f5e84c50789d76d63) · [Raw records](../../../results/transfer/car-ars/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released ARS controller has widths 2 → 16 → 1 from input to motor. The archive records 501,072 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 6,987 decisions, 111,792 hidden values and 6,987 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 218.3 | 96.58 | 0 | 0 |
| zero | 32 | 0/32 | 999.0 | 0.00 | 0 | 32 |
| random | 32 | 0/32 | 999.0 | -33.07 | 0 | 32 |
| discovery | 256 | 256/256 | 243.5 | 96.63 | 0 | 0 |
| validation | 128 | 128/128 | 249.9 | 96.75 | 0 | 0 |
| test | 256 | 256/256 | 242.1 | 96.65 | 0 | 0 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 227,223 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 0.00% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.93e-08.

Discovery yielded 16 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.83778 | 0.77502 | 0.06277 | 0.05817 | 0.06734 |
| Depth 2 | 0.73880 | 0.65516 | 0.08364 | 0.07336 | 0.09475 |
| Depth 4 | 0.88431 | 0.85046 | 0.03386 | 0.02682 | 0.04091 |
| Linear | 0.63489 | 0.63489 | 0.00000 | -0.00000 | 0.00000 |
| Formula | 0.77843 | 0.74378 | 0.03465 | 0.01695 | 0.05789 |
| Mean | 0.00000 | 0.00000 | -0.00000 | -0.00000 | 0.00000 |

Qwen provided 32 descriptions with all required fields in 32 requests, including the control panel. 1 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 51.6% for a known rule, 46.1% for its reversal and 50.8% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 55.47% | 51.44% | 4.03% | 1.97% | 6.30% | 58.86% |
| Rotated | 46.29% | 46.27% | 0.02% | -3.02% | 2.99% | 46.29% |

The native description advantage is inconclusive. Gemma produced 16 distinct sequences over 16 native targets. Untied accuracy excludes exact activation ties.

Matching covered 127 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 8 was selected in discovery. Mean projected command change was +0.18259 (+0.17025 to +0.19542). Its advantage over same-layer peers was +0.12888 (+0.12055 to +0.13754), and over equal-length random directions +0.16996 (+0.15752 to +0.18295). The rule's sign accuracy gain over shuffling was +0.60673 (+0.59957 to +0.61413). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 115.4528 | 1.0000 | 0.0000 |
| peers | 0.0537 | 0.0587 | 116.1383 | 1.0000 | 0.0000 |
| swap | 0.1826 | 0.1826 | 117.7677 | 1.0000 | 0.0000 |
| random | 0.0126 | 0.1187 | 116.0236 | 1.0000 | 0.0000 |
| mean | 0.0855 | 0.0855 | 117.1024 | 1.0000 | 0.0000 |
| zero | 0.0993 | 0.1879 | 116.3701 | 1.0000 | 0.0000 |
| held mean | 0.0855 | 0.0855 | 160.6378 | 1.0000 | 0.0000 |
| held zero | 0.0993 | 0.1879 | 156.7598 | 1.0000 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +1.8124e-05 (+9.8604e-06 to +2.6759e-05) | -3.9569e-06 (-1.4491e-05 to +6.4045e-06) |
| Position | +9.0619e-05 (+4.9302e-05 to +0.00013379) | -1.9785e-05 (-7.2457e-05 to +3.2023e-05) |
| Velocity | +1.8037e-05 (+9.2112e-06 to +2.7244e-05) | -4.2003e-06 (-1.4853e-05 to +6.2935e-06) |
| Road height | -0.00049812 (-0.00058312 to -0.00041893) | -3.1362e-05 (-7.0518e-05 to +6.415e-06) |

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +2.315 (+0.2874 to +4.8346), held zero +41.307 (+34.374 to +48.217), held mean +45.185 (+39.141 to +51.292). The fraction with any activation outside that layer’s discovery ranges was 0.00% for a swap and 99.95% for a matched random perturbation.

Exploratory direction check on 127 opposite passes. After seeing Qwen’s examples and before opening the test we manually selected unqualified velocity rules. The selection covered 9 of 32 targets. The table gives the predicted side, fraction correct with half credit for ties, uncorrected 95% reset intervals and the tree’s ordering accuracy for native targets. Mixed targets use the writer’s original rotated panel. The IDs are from the complete writer list. This checks only one ordering in selected statements.

| ID | Panel | Larger | Ties | Correct | 95% interval | Tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Native | Right | 39 | 15.4% | 11.4% to 19.3% | 78.7% |
| 7 | Native | Left | 93 | 63.4% | 59.4% to 67.3% | 57.1% |
| 8 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 12 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 21 | Mixed | Left | 0 | 79.5% | 72.4% to 86.6% | — |
| 23 | Mixed | Right | 0 | 61.4% | 52.8% to 70.1% | — |
| 25 | Mixed | Right | 0 | 96.1% | 92.1% to 99.2% | — |
| 26 | Mixed | Right | 0 | 78.0% | 70.1% to 85.0% | — |
| 29 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |

| ID | Untied accuracy | Mean signed gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.0% | -0.8311 | -1.0323 | -0.6443 |
| 7 | 100.0% | +0.4465 | +0.2797 | +0.6334 |
| 8 | 100.0% | +1.6485 | +1.5161 | +1.7875 |
| 12 | 100.0% | +1.6412 | +1.4744 | +1.8165 |
| 21 | 79.5% | +0.7060 | +0.5351 | +0.8827 |
| 23 | 61.4% | +0.3398 | +0.2083 | +0.4893 |
| 25 | 96.1% | +0.7414 | +0.6326 | +0.8589 |
| 26 | 78.0% | +0.5765 | +0.3565 | +0.8836 |
| 29 | 100.0% | +1.4006 | +1.2336 | +1.5807 |

The signed gap subtracts the standardized response on the other pass from the one on the predicted side. The ordering test is descriptive. These statements represent a selected subset of the explanations. Neither a positive nor a negative result settles the blind reading question.
<!-- end-run-record -->
