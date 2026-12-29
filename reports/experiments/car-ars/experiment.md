<!-- run-record -->
# MountainCar ARS · Controls complete

[Checkpoint](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/tree/b073bb92555e8d2c32ab2b0f5e84c50789d76d63) · [Raw records](../../../results/transfer/car-ars/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released ARS controller has widths 2 → 16 → 1 from input to motor. The archive records 501,072 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 6,987 decisions, 111,792 hidden values and 6,987 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 218.3 | 96.58 | 0 | 0 |
| zero | 32 | 0/32 | 999.0 | 0.00 | 0 | 32 |
| random | 32 | 0/32 | 999.0 | -33.07 | 0 | 32 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +1 (+1 to +1) for random.

The offline trajectory audit covered 70,923 commands across the following phases (pilot, controls). It recomputed first arrivals, stops, speed, rewards and the sampling indices from the archives. An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost.

In the intact pilot, 0.00% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.93e-08.
<!-- end-run-record -->
