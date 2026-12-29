<!-- run-record -->
# Swimmer · Inputs frozen

[Checkpoint](https://huggingface.co/sb3/ppo-Swimmer-v3/tree/33f1057630e96cd29243427647653bf2179864f4) · [Raw records](../../../results/transfer/swimmer/) · [Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)

The released PPO controller has widths 9 → 64 → 64 → 2 from input to motor. The archive records 1,001,472 training steps and seed 0. The policy remains fixed.

The Stable Baselines3 1.5.1a8 reference comparison covered 32,000 decisions, 4,096,000 hidden values and 64,000 motor values. Maximum absolute discrepancies were 0 for hidden values and 0 for bounded commands. This checks the adapter on the archived inputs. It does not reproduce the original hardware.

| Phase or arm | Starts | Speed | Steps | Return | Falls | Cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 32 | 0.2698 | 1000.0 | 269.64 | 0 | 32 |
| zero | 32 | -0.0022 | 1000.0 | -2.22 | 0 | 32 |
| random | 32 | -0.0027 | 1000.0 | -2.81 | 0 | 32 |
| discovery | 256 | 0.2693 | 1000.0 | 269.18 | 0 | 256 |
| validation | 128 | 0.2688 | 1000.0 | 268.65 | 0 | 128 |

Zero and uniform random actions use the intact pilot's reset seeds. Contrasts use forward speed. The original minus control estimates with paired 95% intervals are +0.272 (+0.26585 to +0.27785) for zero and +0.27252 (+0.26783 to +0.27709) for random.

The offline trajectory audit covered 480,000 commands across the following phases (pilot, controls, discovery, validation). It checked arrivals, stops, speed, return totals and the sampling indices from the archives.

In the intact pilot, 48.33% of motor values were exactly at a command limit. The maximum discrepancy from computing the output constraint in double precision was 0.

Discovery yielded 128 varying and 0 constant responses. All retain individual records.

Qwen provided 256 descriptions with all required fields in 256 requests, including the control panel. 114 exceeded the word limit. No entry is filtered on length.

Gemma failed calibration. Accuracy was 63.3% for a known rule, 57.0% for its reversal and 62.5% without a description.
<!-- end-run-record -->
