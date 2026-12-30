<!-- run-record -->
# BipedalWalker · Inputs frozen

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

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 525,783 commands across the following phases (pilot, controls, discovery, validation). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 21.82% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 76 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 52.3% for a known rule, 50.8% for its reversal and 53.1% without a description.
<!-- end-run-record -->
