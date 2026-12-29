<!-- run-record -->
# PointMass · Controls complete

[Checkpoint](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0/tree/6e0c4d931208fa66bff14ae1a24aaab30092df7e) · [Raw records](../../../results/transfer/pointmass/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released DDPG controller has widths 4 → 300 → 200 → 2 from input to motor. The archive records 1,000,000 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.7.0 reference comparison covered 32,000 decisions, 16,000,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Arrivals | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 32/32 | 1000.0 | 886.47 | 0 | 32 |
| zero | 32 | 0/32 | 1000.0 | 18.59 | 0 | 32 |
| random | 32 | 1/32 | 1000.0 | 21.29 | 0 | 32 |

| Phase or arm | Arrivals | First entry | Occupancy | Closest | Crossed |
| --- | ---: | ---: | ---: | ---: | ---: |
| pilot | 32/32 | 131.5 | 88.1% | 0.00196 | 62.5% |
| zero | 0/32 | — | 0.0% | 0.22169 | 0.0% |
| random | 1/32 | 129.0 | 1.7% | 0.19700 | 3.1% |

First entry is the median decision among trips that reached the target, including entries at reset. Occupancy averages each trip's fraction of post-command states inside the target. Closest averages minimum distance to the center, including reset. Crossed is the fraction entering the opposite half-plane relative to the starting radius. A lateral detour can cross that plane without ever entering the target.

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use arrival fractions. The original minus control estimates with paired 95% intervals are +1 (+1 to +1) for zero and +0.96875 (+0.90625 to +1) for random.

Supplementary marginal 95% Clopper–Pearson intervals for arrival on independent resets are actor 89.11% to 100.00%, zero 0.00% to 10.89%, random 0.08% to 16.22%. These quantify each rate separately. Identical paired outcomes can give an empirical bootstrap interval of zero width even with uncertain future success.

The offline trajectory audit covered 96,000 commands across the following phases (pilot, controls). It checked arrivals, stops, speed, return totals and the sampling indices from the archives. The recorded physical states also reproduce the observations, proximity, control penalty and reward at each step. Arrival includes reset. Occupancy counts only states after commands, so a brief crossing need not imply staying inside.

In the intact pilot, 3.51% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 8.89e-08.
<!-- end-run-record -->
