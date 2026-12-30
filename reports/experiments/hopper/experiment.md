<!-- run-record -->
# Hopper · Inputs frozen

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

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +1.4523 (+1.436 to +1.4666) for zero and +1.6155 (+1.5481 to +1.6846) for random.

The offline trajectory audit covered 421,349 commands across the following phases (pilot, controls, discovery, validation). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 4.56% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 412 varying and 100 constant responses. All retain individual records.

Qwen provided 1024 descriptions with all required fields in 1024 requests, including the control panel. 394 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 49.2% for a known rule, 44.5% for its reversal and 50.8% without a description.
<!-- end-run-record -->
