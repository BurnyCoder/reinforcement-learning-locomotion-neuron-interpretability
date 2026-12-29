<!-- run-record -->
# Swimmer · Neuron study complete

[Checkpoint](https://huggingface.co/sb3/ppo-Swimmer-v3/tree/33f1057630e96cd29243427647653bf2179864f4) · [Raw records](../../../results/transfer/swimmer/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 9 → 64 → 64 → 2 from input to motor. The archive records 1,001,472 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 32,000 decisions, 4,096,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Speed | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 0.2698 | 1000.0 | 269.64 | 0 | 32 |
| zero | 32 | -0.0022 | 1000.0 | -2.22 | 0 | 32 |
| random | 32 | -0.0027 | 1000.0 | -2.81 | 0 | 32 |
| discovery | 256 | 0.2693 | 1000.0 | 269.18 | 0 | 256 |
| validation | 128 | 0.2688 | 1000.0 | 268.65 | 0 | 128 |
| test | 256 | 0.2691 | 1000.0 | 268.97 | 0 | 256 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +0.272 (+0.26585 to +0.27785) for zero and +0.27252 (+0.26783 to +0.27709) for random.

The offline trajectory audit covered 736,000 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 48.33% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.94850 | 0.93559 | 0.01291 | 0.01226 | 0.01358 |
| Depth 2 | 0.88953 | 0.86538 | 0.02415 | 0.02160 | 0.02852 |
| Depth 4 | 0.97277 | 0.96679 | 0.00599 | 0.00489 | 0.00755 |
| Linear | 0.95393 | 0.95393 | 0.00000 | -0.00000 | 0.00000 |
| Formula | 0.85916 | 0.85083 | 0.00832 | 0.00231 | 0.01341 |
| Mean | 0.00000 | -0.00000 | 0.00000 | -0.00000 | 0.00000 |

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 114 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 63.3% for a known rule, 57.0% for its reversal and 62.5% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 50.31% | 49.68% | 0.62% | -0.24% | 1.54% | 50.31% |
| Rotated | 50.17% | 49.48% | 0.69% | 0.17% | 1.30% | 50.17% |

The native description advantage is inconclusive. Gemma produced 63 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 48 was selected in discovery. Mean projected command change was +0.16222 (+0.14233 to +0.18205). Its advantage over same-layer peers was +0.12755 (+0.11073 to +0.14423), and over equal-length random directions +0.15509 (+0.13574 to +0.17457). The rule's sign accuracy gain over shuffling was +0.22793 (+0.19129 to +0.26527). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Speed | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 491.7500 | 0.2143 | 0.0000 |
| peers | 0.0347 | 0.0429 | 491.7500 | 0.2133 | 0.0000 |
| swap | 0.1622 | 0.1256 | 491.7500 | 0.2125 | 0.0000 |
| random | 0.0071 | 0.0528 | 491.7500 | 0.2134 | 0.0000 |
| mean | 0.0394 | 0.0723 | 491.7500 | 0.2135 | 0.0000 |
| zero | 0.0395 | 0.0731 | 491.7500 | 0.2139 | 0.0000 |
| held mean | 0.0394 | 0.0723 | 491.7500 | 0.2226 | 0.0000 |
| held zero | 0.0395 | 0.0731 | 491.7500 | 0.2227 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. The two differences use the first internal joint minus the second, in radians and radians per second. A single time point cannot establish a change in stroke timing.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +0.048182 (+0.034296 to +0.062205) | +0.0020546 (-0.0014111 to +0.0056097) |
| Joint angle difference | +0.0386 (+0.026718 to +0.050715) | +0.0022834 (-0.00071541 to +0.00535) |
| Joint rate difference | +0.16683 (+0.10005 to +0.24479) | +0.023707 (+0.0041326 to +0.044838) |

For the full remaining trip, paired changes in mean x speed from the original were swap -0.001767 (-0.0037055 to +0.00017059), held zero +0.0084825 (+0.006553 to +0.010424), held mean +0.008302 (+0.0063278 to +0.010259).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 22.27% for a matched random perturbation.

Layer 1, unit 46 was selected in discovery. Mean projected command change was +0.18426 (+0.16211 to +0.20597). Its advantage over same-layer peers was +0.13622 (+0.11916 to +0.15312), and over equal-length random directions +0.17455 (+0.15408 to +0.19456). The rule's sign accuracy gain over shuffling was +0.25695 (+0.20941 to +0.30543). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Speed | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 491.7500 | 0.2143 | 0.0000 |
| peers | 0.0480 | 0.0598 | 491.7500 | 0.2135 | 0.0000 |
| swap | 0.1843 | 0.1390 | 491.7500 | 0.2136 | 0.0000 |
| random | 0.0097 | 0.0806 | 491.7500 | 0.2131 | 0.0000 |
| mean | 0.0786 | 0.1027 | 491.7500 | 0.2145 | 0.0000 |
| zero | 0.0792 | 0.1037 | 491.7500 | 0.2134 | 0.0000 |
| held mean | 0.0786 | 0.1027 | 491.7500 | 0.2139 | 0.0000 |
| held zero | 0.0792 | 0.1037 | 491.7500 | 0.2143 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. The two differences use the first internal joint minus the second, in radians and radians per second. A single time point cannot establish a change in stroke timing.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +0.062252 (+0.047057 to +0.078107) | +0.0019928 (-0.0031299 to +0.0071231) |
| Joint angle difference | +0.049312 (+0.036144 to +0.062856) | +0.0040445 (-0.00036564 to +0.0084629) |
| Joint rate difference | +0.23835 (+0.15539 to +0.33421) | +0.031224 (+0.0004814 to +0.062225) |

For the full remaining trip, paired changes in mean x speed from the original were swap -0.00062953 (-0.0023093 to +0.0010896), held zero +4.8352e-05 (-0.0020077 to +0.0020015), held mean -0.00040729 (-0.002368 to +0.0014818).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 96.78% for a matched random perturbation.
<!-- end-run-record -->
