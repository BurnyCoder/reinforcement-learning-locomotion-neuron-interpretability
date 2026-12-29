<!-- run-record -->
# BipedalWalker · Pilot complete

[Checkpoint](https://huggingface.co/sb3/ppo-BipedalWalker-v3/tree/6f273ce3c816ae9331520c2eb2590e486f2bf7a3) · [Raw records](../../../results/transfer/walker/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 24 → 64 → 64 → 4 from input to motor. The archive records 5,046,272 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 38,942 decisions, 4,984,576 hidden values and 155,768 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 1216.9 | 287.45 | 0 | 0 |

The offline trajectory audit covered 38,942 commands across the following phases (pilot). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 21.82% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.
<!-- end-run-record -->
