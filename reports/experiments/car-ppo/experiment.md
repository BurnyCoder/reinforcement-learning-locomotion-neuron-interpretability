<!-- run-record -->
# MountainCar PPO · Controls complete

[Checkpoint](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0/tree/2111a66bf69db028cd2db582aa004d58a735effd) · [Raw records](../../../results/transfer/car-ppo/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 2 → 64 → 64 → 1 from input to motor. The archive records 20,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a6 reference comparison covered 10,297 decisions, 1,318,016 hidden values and 10,297 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 321.8 | 93.88 | 0 | 0 |
| zero | 32 | 0/32 | 999.0 | 0.00 | 0 | 32 |
| random | 32 | 0/32 | 999.0 | -33.17 | 0 | 32 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.00% to 10.89%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 74,233 commands across the following phases (pilot, controls). It recomputed first arrivals, stops, speed, rewards and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 3.01% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.
<!-- end-run-record -->
