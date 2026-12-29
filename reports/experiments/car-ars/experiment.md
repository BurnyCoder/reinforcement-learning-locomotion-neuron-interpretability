<!-- run-record -->
# MountainCar ARS · Inputs frozen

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

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 165,242 commands across the following phases (pilot, controls, discovery, validation). It recomputed first arrivals, stops, speed, rewards and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 0.00% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.93e-08.

Discovery yielded 16 varying and 0 constant responses. All retain individual records.

Qwen provided 32 descriptions with all required fields in 32 requests, including the control panel. 1 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 51.6% for a known rule, 46.1% for its reversal and 50.8% without a description.
<!-- end-run-record -->
