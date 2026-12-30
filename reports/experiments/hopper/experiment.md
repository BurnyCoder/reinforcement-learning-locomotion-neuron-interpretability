<!-- run-record -->
# Hopper · Neuron study complete

[Checkpoint](https://huggingface.co/sb3/ppo-Hopper-v3/tree/b29cb577cb3a22dd876300081851d47806b24cfa) · [Raw records](../../../results/transfer/hopper/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 11 → 256 → 256 → 3 from input to motor. The archive records 1,000,448 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 32,000 decisions, 16,384,000 hidden values and 96,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Speed | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 1.4098 | 1000.0 | 2409.29 | 0 | 32 |
| zero | 32 | -0.0425 | 145.7 | 139.84 | 32 | 0 |
| random | 32 | -0.2057 | 21.5 | 17.23 | 32 | 0 |
| discovery | 256 | 1.4111 | 1000.0 | 2410.57 | 0 | 256 |
| validation | 128 | 1.4095 | 1000.0 | 2409.06 | 0 | 128 |
| test | 256 | 1.4107 | 1000.0 | 2410.21 | 0 | 256 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +1.4523 (+1.436 to +1.4666) for zero and +1.6155 (+1.5481 to +1.6846) for random.

The offline trajectory audit covered 677,349 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 4.56% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 412 varying and 100 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.87474 | 0.79553 | 0.07922 | 0.07787 | 0.08055 |
| Depth 2 | 0.77122 | 0.67065 | 0.10057 | 0.09723 | 0.10329 |
| Depth 4 | 0.92265 | 0.87011 | 0.05253 | 0.05130 | 0.05374 |
| Linear | 0.82684 | 0.82684 | 0.00000 | -0.00000 | 0.00000 |
| Formula | 0.66764 | 0.66157 | 0.00607 | 0.00254 | 0.00944 |
| Mean | 0.00000 | -0.00000 | 0.00000 | 0.00000 | 0.00000 |

Qwen provided 1024 descriptions with all required fields in 1024 requests, including the control panel. 394 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 49.2% for a known rule, 44.5% for its reversal and 50.8% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 50.33% | 50.23% | 0.11% | -0.28% | 0.56% | 50.64% |
| Rotated | 49.93% | 50.00% | -0.06% | -0.52% | 0.42% | 49.92% |

The native description advantage is inconclusive. Gemma produced 132 distinct sequences over 512 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 77 was selected in discovery. Mean projected command change was +0.048282 (+0.04319 to +0.053313). Its advantage over same-layer peers was +0.037257 (+0.03284 to +0.041584), and over equal-length random directions +0.050827 (+0.04474 to +0.056885). The rule's sign accuracy gain over shuffling was +0.28395 (+0.2457 to +0.31859). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Speed | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 281.3789 | 1.5945 | 0.0000 |
| peers | 0.0110 | 0.0235 | 281.3789 | 1.5942 | 0.0000 |
| swap | 0.0483 | 0.0346 | 281.3789 | 1.5942 | 0.0000 |
| random | -0.0025 | 0.0445 | 281.3789 | 1.5944 | 0.0000 |
| mean | 0.0242 | 0.0272 | 281.3789 | 1.5948 | 0.0000 |
| zero | 0.0251 | 0.0388 | 281.3789 | 1.5955 | 0.0000 |
| held mean | 0.0242 | 0.0272 | 281.3789 | 1.6192 | 0.0000 |
| held zero | 0.0251 | 0.0388 | 281.3789 | 1.6513 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Torso tilt is in radians. The vertical speed comes from the clipped policy observation. This snapshot alone cannot distinguish takeoff from landing.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | -0.00022596 (-0.00042994 to -9.902e-06) | -0.0003957 (-0.0006718 to -0.00012397) |
| Height | +3.6887e-06 (-1.033e-05 to +1.6881e-05) | +2.7394e-05 (+3.321e-06 to +5.098e-05) |
| Observed vertical speed | +0.0006023 (+6.7816e-06 to +0.0011674) | +0.0011528 (+0.00022505 to +0.0020651) |
| Torso tilt | -0.00012687 (-0.00017435 to -7.6242e-05) | -9.1448e-05 (-0.00015318 to -3.1322e-05) |

For the full remaining trip, paired changes in mean x speed from the original were swap -0.00029248 (-0.00094747 to +0.00036109), held zero +0.056788 (+0.052797 to +0.060897), held mean +0.024734 (+0.022827 to +0.026747).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 1.56% for a swap and 90.62% for a matched random perturbation.

Layer 1, unit 233 was selected in discovery. Mean projected command change was +0.077881 (+0.07047 to +0.085025). Its advantage over same-layer peers was +0.071307 (+0.0639 to +0.078388), and over equal-length random directions +0.077989 (+0.070337 to +0.085437). The rule's sign accuracy gain over shuffling was +0.43164 (+0.40804 to +0.45203). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Speed | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 281.3789 | 1.5945 | 0.0000 |
| peers | 0.0066 | 0.0242 | 281.3789 | 1.5950 | 0.0000 |
| swap | 0.0779 | 0.0546 | 281.3789 | 1.5948 | 0.0000 |
| random | -0.0001 | 0.0414 | 281.3789 | 1.5945 | 0.0000 |
| mean | 0.0381 | 0.0303 | 281.3789 | 1.5945 | 0.0000 |
| zero | 0.0372 | 0.0342 | 281.3789 | 1.5953 | 0.0000 |
| held mean | 0.0381 | 0.0303 | 281.3789 | 1.6389 | 0.0000 |
| held zero | 0.0372 | 0.0342 | 281.3789 | 1.6668 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Torso tilt is in radians. The vertical speed comes from the clipped policy observation. This snapshot alone cannot distinguish takeoff from landing.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +0.00092526 (+0.00060003 to +0.0012897) | -0.00027768 (-0.00047499 to -9.0624e-05) |
| Height | -3.3329e-05 (-5.4719e-05 to -1.3183e-05) | +1.9517e-05 (+2.5192e-06 to +3.6475e-05) |
| Observed vertical speed | -0.001433 (-0.0024149 to -0.00052734) | +0.00094337 (+0.00032128 to +0.0016011) |
| Torso tilt | +0.00025894 (+0.00018615 to +0.00034107) | -5.2658e-05 (-0.00010386 to -6.0985e-06) |

For the full remaining trip, paired changes in mean x speed from the original were swap +0.0003089 (-0.00052993 to +0.0012444), held zero +0.07232 (+0.067293 to +0.077625), held mean +0.044359 (+0.041102 to +0.047752).

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0 (+0 to +0), held zero +0 (+0 to +0), held mean +0 (+0 to +0). A short trip can also reflect an early fall. The fraction with any activation outside that layer’s discovery ranges was 1.95% for a swap and 93.75% for a matched random perturbation.
<!-- end-run-record -->
