<!-- run-record -->
# MountainCar PPO · Pilot complete

[Checkpoint](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0/tree/2111a66bf69db028cd2db582aa004d58a735effd) · [Raw records](../../../results/transfer/car-ppo/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 2 → 64 → 64 → 1 from input to motor. The archive records 20,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a6 reference comparison covered 10,297 decisions, 1,318,016 hidden values and 10,297 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 321.8 | 93.88 | 0 | 0 |

The offline trajectory audit covered 10,297 commands across the following phases (pilot). It recomputed first arrivals, stops, speed, rewards and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 3.01% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.
<!-- end-run-record -->
