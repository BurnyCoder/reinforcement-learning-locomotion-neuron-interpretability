<!-- run-record -->
# MountainCar PPO · Neuron study complete

[Checkpoint](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0/tree/2111a66bf69db028cd2db582aa004d58a735effd) · [Raw records](../../../results/transfer/car-ppo/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 2 → 64 → 64 → 1 from input to motor. The archive records 20,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a6 reference comparison covered 10,297 decisions, 1,318,016 hidden values and 10,297 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 321.8 | 93.88 | 0 | 0 |
| zero | 32 | 0/32 | 999.0 | 0.00 | 0 | 32 |
| random | 32 | 0/32 | 999.0 | -33.17 | 0 | 32 |
| discovery | 256 | 256/256 | 302.8 | 93.93 | 0 | 0 |
| validation | 128 | 128/128 | 297.3 | 94.13 | 0 | 0 |
| test | 256 | 256/256 | 300.4 | 93.90 | 0 | 0 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 266,710 commands across the following phases (pilot, controls, discovery, validation, test). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 3.01% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

The primary transfer comparison uses 32 rotations and 256 new starts. The other rules use 4 rotations. Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks.

| Predictor | Native | Rotated | Gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 3 | 0.84348 | 0.85143 | -0.00794 | -0.01013 | -0.00586 |
| Depth 2 | 0.72200 | 0.73342 | -0.01143 | -0.01488 | -0.00822 |
| Depth 4 | 0.91521 | 0.91988 | -0.00467 | -0.00640 | -0.00313 |
| Linear | 0.88956 | 0.88956 | 0.00000 | -0.00000 | 0.00000 |
| Formula | 0.89217 | 0.89986 | -0.00769 | -0.01088 | -0.00456 |
| Mean | 0.00000 | -0.00000 | 0.00000 | -0.00000 | 0.00000 |

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 10 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 52.3% for a known rule, 47.7% for its reversal and 53.9% without a description.

| Basis | Assigned | Shuffled | Gain | Low 95% | High 95% | Untied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 51.73% | 51.09% | 0.65% | -0.71% | 1.93% | 51.73% |
| Rotated | 52.64% | 50.78% | 1.86% | 0.29% | 3.52% | 52.64% |

The native description advantage is inconclusive. Gemma produced 124 distinct sequences over 128 native targets. Untied accuracy excludes exact activation ties.

Matching covered 128 of 128 scheduled test starts. The estimates below condition on a match. Both directions count equally within each start.

Commands were identical on 0.0% of matches. Those projections count as zero. Each registered comparison uses the same recipients.

Layer 0, unit 11 was selected in discovery. Mean projected command change was +0.095304 (+0.088689 to +0.10214). Its advantage over same-layer peers was +0.085287 (+0.079478 to +0.091304), and over equal-length random directions +0.093718 (+0.087178 to +0.10038). The rule's sign accuracy gain over shuffling was +0.47684 (+0.47285 to +0.4809). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 150.0156 | 1.0000 | 0.0000 |
| peers | 0.0100 | 0.0241 | 150.0449 | 1.0000 | 0.0000 |
| swap | 0.0953 | 0.0953 | 150.8672 | 1.0000 | 0.0000 |
| random | 0.0016 | 0.0321 | 149.9961 | 1.0000 | 0.0000 |
| mean | 0.0462 | 0.0490 | 149.9805 | 1.0000 | 0.0000 |
| zero | 0.0460 | 0.0502 | 149.9922 | 1.0000 | 0.0000 |
| held mean | 0.0462 | 0.0490 | 175.7539 | 1.0000 | 0.0000 |
| held zero | 0.0460 | 0.0502 | 176.2305 | 1.0000 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +2.8148e-06 (+9.6634e-07 to +4.7402e-06) | -3.5313e-07 (-3.391e-06 to +2.6737e-06) |
| Position | +1.4074e-05 (+4.8317e-06 to +2.3701e-05) | -1.7656e-06 (-1.6955e-05 to +1.3369e-05) |
| Velocity | +2.2999e-06 (+1.4309e-07 to +4.495e-06) | -3.8135e-07 (-3.3889e-06 to +2.6157e-06) |
| Road height | -0.00027736 (-0.00032199 to -0.00023434) | -4.3588e-06 (-1.6505e-05 to +7.3788e-06) |

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap +0.85156 (-0.10938 to +2.3867), held zero +26.215 (+20.758 to +31.781), held mean +25.738 (+20.379 to +31.219). The fraction with any activation outside that layer’s discovery ranges was 0.39% for a swap and 60.99% for a matched random perturbation.

Layer 1, unit 19 was selected in discovery. Mean projected command change was +0.065314 (+0.060167 to +0.070699). Its advantage over same-layer peers was +0.042719 (+0.039212 to +0.046371), and over equal-length random directions +0.066886 (+0.06146 to +0.0726). The rule's sign accuracy gain over shuffling was +0.55254 (+0.55035 to +0.55477). Intervals are pointwise paired 95% intervals.

| Arm | Projection | Motor MAE | Steps | Hit | Fell |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0.0000 | 0.0000 | 150.0156 | 1.0000 | 0.0000 |
| peers | 0.0226 | 0.0260 | 149.9907 | 1.0000 | 0.0000 |
| swap | 0.0653 | 0.0653 | 149.9688 | 1.0000 | 0.0000 |
| random | -0.0016 | 0.0266 | 150.0171 | 1.0000 | 0.0000 |
| mean | 0.0322 | 0.0386 | 149.9922 | 1.0000 | 0.0000 |
| zero | 0.0322 | 0.0402 | 149.9844 | 1.0000 | 0.0000 |
| held mean | 0.0322 | 0.0386 | 166.0977 | 1.0000 | 0.0000 |
| held zero | 0.0322 | 0.0402 | 166.2344 | 1.0000 | 0.0000 |

Motor MAE is the mean absolute change per bounded command component. Later outcomes refer to the suffix after the matched state. A held replacement continues until the task ends. Other changes last one decision.

The next table shows the change from the original motion after five decisions or at an earlier stop. Mean x speed uses the elapsed part of that window. Other rows describe the last pose. Each column gives a signed paired mean and a pointwise 95% interval. Opposite changes can cancel across the two directions of a swap. Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.

| Early change | Donor swap | Random direction |
| --- | ---: | ---: |
| Mean x speed | +3.0151e-07 (-3.3459e-07 to +1.0784e-06) | -1.5093e-06 (-3.6475e-06 to +6.7478e-07) |
| Position | +1.5076e-06 (-1.673e-06 to +5.3921e-06) | -7.5463e-06 (-1.8238e-05 to +3.3739e-06) |
| Velocity | -1.8485e-08 (-8.9671e-07 to +9.5047e-07) | -1.4734e-06 (-3.6036e-06 to +6.9681e-07) |
| Road height | -0.00019768 (-0.00023221 to -0.00016537) | +7.6076e-06 (-1.3225e-06 to +1.6676e-05) |

Changes in remaining decisions relative to the original, with paired 95% intervals, were swap -0.046875 (-0.11719 to +0.019531), held zero +16.219 (+11.504 to +21.145), held mean +16.082 (+11.348 to +21.039). The fraction with any activation outside that layer’s discovery ranges was 1.56% for a swap and 67.48% for a matched random perturbation.

Exploratory direction check on 128 opposite passes. After seeing some examples and before opening the test, a fixed grammar selected complete velocity predictions in the first rule field. The selection covered 37 of 256 targets. The table gives the predicted side, fraction correct with half credit for ties, uncorrected 95% reset intervals and the tree’s ordering accuracy for native targets. Mixed targets use the writer’s original rotated panel. The IDs are from the complete writer list. This checks only one ordering in selected statements.

| ID | Panel | Larger | Ties | Correct | 95% interval | Tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 7 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 99.2% |
| 11 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 19 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 94.9% |
| 27 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 33 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 36 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 81.6% |
| 45 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 96.9% |
| 46 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 94.9% |
| 49 | Native | Right | 0 | 100.0% | 100.0% to 100.0% | 76.2% |
| 56 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 92.6% |
| 70 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 100.0% |
| 76 | Native | Left | 0 | 99.2% | 97.7% to 100.0% | 67.6% |
| 84 | Native | Left | 0 | 100.0% | 100.0% to 100.0% | 77.3% |
| 89 | Native | Right | 0 | 12.5% | 7.0% to 18.8% | 60.5% |
| 122 | Native | Right | 0 | 0.0% | 0.0% to 0.0% | 99.6% |
| 134 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |
| 137 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |
| 144 | Mixed | Left | 0 | 0.0% | 0.0% to 0.0% | — |
| 147 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |
| 151 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 154 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |
| 156 | Mixed | Right | 0 | 100.0% | 100.0% to 100.0% | — |
| 163 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 167 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 168 | Mixed | Left | 0 | 84.4% | 77.3% to 90.6% | — |
| 188 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 202 | Mixed | Right | 0 | 96.9% | 93.8% to 99.2% | — |
| 208 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 209 | Mixed | Right | 0 | 10.2% | 5.5% to 15.6% | — |
| 214 | Mixed | Right | 0 | 58.6% | 50.0% to 67.2% | — |
| 219 | Mixed | Left | 0 | 95.3% | 91.4% to 98.4% | — |
| 225 | Mixed | Left | 0 | 96.9% | 93.8% to 99.2% | — |
| 236 | Mixed | Left | 0 | 99.2% | 97.7% to 100.0% | — |
| 240 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 245 | Mixed | Left | 0 | 100.0% | 100.0% to 100.0% | — |
| 246 | Mixed | Right | 0 | 31.2% | 23.4% to 39.8% | — |

| ID | Untied accuracy | Mean signed gap | Low 95% | High 95% |
| --- | ---: | ---: | ---: | ---: |
| 1 | 100.0% | +1.6463 | +1.5027 | +1.7960 |
| 7 | 100.0% | +1.4380 | +1.2921 | +1.5868 |
| 11 | 100.0% | +1.6788 | +1.5589 | +1.8028 |
| 19 | 100.0% | +1.5915 | +1.4803 | +1.7047 |
| 27 | 100.0% | +1.4007 | +1.2653 | +1.5415 |
| 33 | 100.0% | +1.7142 | +1.6009 | +1.8293 |
| 36 | 100.0% | +0.8819 | +0.8002 | +0.9676 |
| 45 | 100.0% | +0.9758 | +0.8682 | +1.0894 |
| 46 | 100.0% | +1.0181 | +0.9046 | +1.1402 |
| 49 | 100.0% | +1.3062 | +1.1717 | +1.4455 |
| 56 | 100.0% | +1.2011 | +1.0995 | +1.3030 |
| 70 | 100.0% | +1.6476 | +1.4998 | +1.7994 |
| 76 | 99.2% | +0.5247 | +0.4500 | +0.6064 |
| 84 | 100.0% | +1.4395 | +1.3108 | +1.5724 |
| 89 | 12.5% | -0.7225 | -0.8527 | -0.5954 |
| 122 | 0.0% | -1.3902 | -1.5017 | -1.2822 |
| 134 | 100.0% | +0.6760 | +0.6081 | +0.7496 |
| 137 | 100.0% | +2.1010 | +1.9261 | +2.2806 |
| 144 | 0.0% | -1.1990 | -1.2953 | -1.1022 |
| 147 | 100.0% | +1.0616 | +0.9887 | +1.1377 |
| 151 | 100.0% | +0.9801 | +0.8900 | +1.0734 |
| 154 | 100.0% | +1.2411 | +1.1281 | +1.3587 |
| 156 | 100.0% | +2.7408 | +2.5011 | +2.9864 |
| 163 | 100.0% | +0.6257 | +0.5838 | +0.6685 |
| 167 | 100.0% | +1.3016 | +1.1899 | +1.4174 |
| 168 | 84.4% | +0.3234 | +0.2581 | +0.3939 |
| 188 | 100.0% | +1.1859 | +1.0527 | +1.3276 |
| 202 | 96.9% | +1.2989 | +1.1761 | +1.4218 |
| 208 | 100.0% | +1.5563 | +1.4195 | +1.6978 |
| 209 | 10.2% | -0.3360 | -0.3898 | -0.2820 |
| 214 | 58.6% | +0.0710 | +0.0329 | +0.1115 |
| 219 | 95.3% | +1.2003 | +1.0653 | +1.3339 |
| 225 | 96.9% | +1.1397 | +1.0270 | +1.2499 |
| 236 | 99.2% | +0.9226 | +0.8029 | +1.0492 |
| 240 | 100.0% | +2.9922 | +2.7527 | +3.2370 |
| 245 | 100.0% | +1.6826 | +1.5880 | +1.7788 |
| 246 | 31.2% | -0.0290 | -0.0940 | +0.0390 |

The signed gap subtracts the standardized response on the other pass from the one on the predicted side. The ordering test is descriptive. These statements represent a selected subset of the explanations. Neither a positive nor a negative result settles the blind reading question.
<!-- end-run-record -->
