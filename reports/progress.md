# Progress

**Release verification, 1 January 2027.** The [new checks](reviews/cpu-release.md) cover recorded trials, [selected controller replays](reviews/cpu-replay.md), [printed reader inputs](reviews/reader-evidence.md) and [visual examples](reviews/hold-evidence.md). The reader limitation and the illustration tie rule affect interpretation. The registered decisions stand. This review used CPU resources only. No training, language generation or paid model calls ran. Unfinished experiments remain paused.

The [independent CPU review](reviews/independent-review.md) reproduced the primary estimate, checked the sampled frames and tested the selected controller replays. It found no need for GPU retraining. [Replay coverage](reviews/independent-controller-table.md) is separate from the historical experiment resource measurements below. No new language model or paid inference ran for the review.

<!-- measured-progress -->
## Study coverage

Rules cover 2,436 of the 2,436 planned neurons (100.0%). 7 of 7 policies have completed the neuron comparisons. These counts describe coverage. They do not measure elapsed or remaining compute.

### Sustained Ant follow-up

Completed stages include Pilot, Discovery, Replication, Full circle. This is an additional study. See the [protocol](ant-clamp-protocol.md) and [results](experiments/ant-hold/experiment.md).

| Phase | Samples | CPU | RAM | GPU | VRAM | Worker CPU | Worker RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 4 | 33.88% | 70.09% | 17.50% | 28.64% | 4.52% | 1.13% |
| screen | 58 | 67.22% | 62.45% | 17.78% | 24.40% | 41.64% | 5.85% |
| freeze | 1 | 18.80% | 53.70% | 18.00% | 21.42% | — | 0.08% |
| replicate | 23 | 68.25% | 59.36% | 2.26% | 22.05% | 40.99% | 5.49% |
| bearings | 4 | 38.02% | 56.60% | 2.00% | 22.49% | — | 2.15% |

The first four percentages cover the entire machine. The last two isolate the simulation and descendants. Simulation uses CPU. Unrelated programs contribute to whole-machine GPU and memory. Short phases may lack a stable CPU sample.

### Additional Ant videos

Completed stages include pilot, screen, replicate, bearings. See the [posture tests](experiments/ant-posture/experiment.md) and [criteria](ant-posture-protocol.md).

| Stage | CPU | RAM | GPU | VRAM | Simulation CPU | Simulation RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 69.53% | 71.65% | 47.25% | 66.83% | — | 0.81% |
| screen | 84.64% | 77.09% | 72.31% | 64.30% | 34.00% | 5.13% |
| freeze | 84.65% | 76.76% | 84.00% | 66.83% | 5.50% | 0.21% |
| replicate | 87.33% | 71.89% | 15.70% | 45.33% | 31.68% | 5.15% |
| bearings | 73.76% | 67.76% | 12.57% | 23.49% | 21.47% | 2.51% |

Device totals include concurrent local language work. The Ant simulator and deterministic actor use CPU.

### PointMass direction tests

Verified stages include pilot, screen, replicate. See [results](experiments/point-hold/experiment.md) and [design](point-hold-protocol.md).

| Stage | CPU | RAM | GPU | VRAM | Simulation CPU | Simulation RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| pilot | 71.36% | 83.16% | 65.33% | 54.71% | 6.78% | 1.46% |
| screen | 89.87% | 81.16% | 44.66% | 30.30% | 19.08% | 5.36% |
| freeze | 93.26% | 78.11% | 55.60% | 34.68% | 4.53% | 0.48% |
| replicate | 90.64% | 91.44% | 82.50% | 50.01% | 10.78% | 2.88% |

### Sustained MountainCar follow-up

[Supplementary results](experiments/car-hold/experiment.md) · Replay worker CPU 21.1% and RAM 2.2%. Machine CPU 42.8%, RAM 59.8%, GPU 20.9% and VRAM 22.0%. Controls worker CPU 20.6% and RAM 3.1%. Machine CPU 48.7%, RAM 59.6%, GPU 15.0% and VRAM 25.9%.

### One-layer MountainCar circuit

On fresh starts the frozen replacement fit-03 passed the planned test. It uses rules for units 4, 8 and 11. It stores 26 numerical values compared with 65 in the original network. It reached the flag on 256 of 256 starts, compared with 256 for the original. The average difference in commands was 2.91% of the full motor range. Silencing unit 8 added an average of 284.7 decisions until arrival or the time limit in the replacement and 35.0 in the original. Under suppression, the replacement timed out on 8 of 510 visits and the original on 0 of 510. The test required the same direction of change. The magnitude differed substantially. [Methods and estimates](experiments/ars-circuit/experiment.md)

| Stage | CPU | RAM | GPU | VRAM | Simulation CPU | Simulation RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fit | 50.99% | 48.00% | 23.30% | 17.08% | 25.50% | 4.73% |
| assess | 53.32% | 48.15% | 20.33% | 17.11% | 27.68% | 4.98% |

The CPU simulation columns cover the worker processes. The other columns describe the whole computer. Fitting includes the stopped replay attempt. No GPU was used by this test.

The [plan](plan.md) has three stages for each controller, covering individual neurons, circuit analysis and reconstruction. Counting these equally gives 9 of 21 completed controller stages (42.9%). The deeper MountainCar circuit is next. This coarse count assigns no partial credit to work underway.

| Later policy | Stage | Rules | Qwen | Gemma | Matched starts |
| --- | --- | ---: | ---: | ---: | ---: |
| MountainCar ARS | Neuron study complete | 16/16 | 32/32 | 32/32 | 127/128 |
| MountainCar PPO | Neuron study complete | 128/128 | 256/256 | 256/256 | 128/128 |
| PointMass | Neuron study complete | 500/500 | 1000/1000 | 1000/1000 | 128/128 |
| Swimmer | Neuron study complete | 128/128 | 256/256 | 256/256 | 128/128 |
| Hopper | Neuron study complete | 512/512 | 1024/1024 | 1024/1024 | 128/128 |
| BipedalWalker | Neuron study complete | 128/128 | 256/256 | 256/256 | 128/128 |

Rules count native neurons. Language counts include a second panel with rotated responses and constant placeholders. Matches refer to held-out interventions. A dash means the measurement is unavailable. See the [run matrix](runs.md) for phase order.

The Windows samples below isolate the dedicated model runner’s busiest GPU engine over the entire interval and its mean dedicated video allocation. CPU covers the local model server, runner and client as a share of total capacity. RAM is the sum of their working sets at the end and can count shared pages twice. An invalid GPU timer suppresses utilization for the window. The count in parentheses records how many failed.

| Controller | Phase | UTC start | Seconds | GPU | VRAM | CPU | RAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MountainCar ARS | write | 2026-12-29T18:57:03 | 32.3 | 73.7% | 39.5% | 6.9% | 6.2% |
| MountainCar ARS | calibrate | 2026-12-29T19:01:23 | 12.2 | 55.6% | 21.7% | 7.0% | 11.5% |
| MountainCar ARS | judge | 2026-12-29T19:05:12 | 32.4 | 45.9% | 21.7% | 6.9% | 11.5% |
| MountainCar PPO | write | 2026-12-29T20:07:17 | 62.6 | 68.6% | 39.5% | 6.9% | 6.2% |
| MountainCar PPO | judge | 2026-12-29T20:20:52 | 62.7 | 47.0% | 21.7% | 7.0% | 11.5% |
| PointMass | write | 2026-12-29T20:54:39 | 77.8 | 69.0% | 39.5% | 6.8% | 6.5% |
| PointMass | judge | 2026-12-29T21:54:15 | 78.0 | 3.6% | 18.4% | 1.0% | 10.7% |
| PointMass | judge | 2026-12-29T21:55:57 | 78.8 | 26.4% | 21.8% | 6.2% | 11.7% |
| Swimmer | write | 2026-12-29T23:01:56 | 77.9 | 52.8% | 39.6% | 6.4% | 6.1% |
| Swimmer | judge | 2026-12-29T23:23:32 | 77.9 | invalid (1) | 21.9% | 6.7% | 11.5% |
| Swimmer | judge | 2026-12-29T23:24:58 | 123.5 | 45.3% | 21.9% | 6.4% | 11.5% |
| Hopper | write | 2026-12-29T23:51:53 | 93.0 | 45.4% | 39.6% | 6.2% | 6.4% |
| Hopper | judge | 2026-12-30T01:08:31 | 93.3 | invalid (1) | 21.9% | 6.4% | 11.8% |
| Hopper | judge | 2026-12-30T01:10:11 | 174.7 | 32.3% | 21.9% | 6.3% | 12.0% |
| BipedalWalker | write | 2026-12-30T02:05:20 | 92.8 | 71.4% | 39.6% | 6.6% | 5.5% |
| BipedalWalker | judge | 2026-12-30T02:36:20 | 92.9 | 52.1% | 21.9% | 6.4% | 11.5% |

Whole-computer means by transfer phase include other programs and concurrent runs. Worker means cover the stage process and its descendants. They exclude the separate inference server. Worker CPU samples require unchanged process membership. Working sets can include shared pages. A short phase can lack any eligible interval.

| Controller | Phase | Samples | CPU | RAM | GPU | VRAM | Worker CPU | Worker RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MountainCar ARS | pilot | 5 | 15.7% | 69.1% | 9.2% | 30.8% | 6.03% | 0.62% |
| MountainCar ARS | controls | 4 | 24.2% | 68.7% | 7.5% | 30.0% | 6.12% | 0.56% |
| MountainCar ARS | discovery | 9 | 17.7% | 67.3% | 6.1% | 29.8% | 5.93% | 0.72% |
| MountainCar ARS | validation | 6 | 22.0% | 67.6% | 8.0% | 28.2% | 6.07% | 0.66% |
| MountainCar ARS | fit | 3 | 20.4% | 67.3% | 8.3% | 29.1% | 6.05% | 0.48% |
| MountainCar ARS | steer-discovery | 2 | 23.8% | 68.3% | 13.5% | 29.0% | — | 2.03% |
| MountainCar ARS | llm-write | 11 | 19.7% | 70.1% | 42.0% | 47.6% | 0.73% | 0.82% |
| MountainCar ARS | llm-calibrate | 11 | 16.1% | 73.7% | 17.5% | 63.8% | 0.74% | 0.81% |
| MountainCar ARS | freeze | 4 | 20.3% | 77.3% | 3.2% | 49.6% | 6.03% | 0.48% |
| MountainCar ARS | test | 13 | 30.7% | 76.7% | 11.8% | 50.9% | 5.98% | 0.65% |
| MountainCar ARS | llm-judge | 8 | 51.7% | 81.8% | 32.1% | 54.0% | 1.54% | 0.78% |
| MountainCar ARS | steer-test | 5 | 65.0% | 83.0% | 48.0% | 54.9% | 29.85% | 3.29% |
| MountainCar ARS | score | 2 | 54.5% | 83.4% | 14.5% | 53.5% | 8.10% | 0.50% |
| MountainCar ARS | llm-score | 1 | 25.7% | 79.2% | 3.0% | 50.9% | — | 0.08% |
| MountainCar PPO | pilot | 12 | 26.9% | 57.4% | 1.6% | 24.0% | 4.93% | 0.88% |
| MountainCar PPO | controls | 5 | 35.7% | 57.9% | 4.2% | 23.9% | 5.87% | 0.57% |
| MountainCar PPO | discovery | 17 | 38.5% | 58.9% | 11.1% | 22.4% | 5.99% | 0.71% |
| MountainCar PPO | validation | 8 | 37.2% | 58.1% | 13.4% | 23.4% | 5.83% | 0.71% |
| MountainCar PPO | fit | 5 | 24.6% | 56.9% | 29.4% | 22.5% | 6.31% | 0.56% |
| MountainCar PPO | steer-discovery | 3 | 55.5% | 58.7% | 1.7% | 23.1% | — | 1.82% |
| MountainCar PPO | llm-write | 45 | 39.4% | 63.5% | 66.7% | 57.2% | 0.61% | 0.93% |
| MountainCar PPO | llm-calibrate | 11 | 28.8% | 65.1% | 13.1% | 58.7% | 0.75% | 0.81% |
| MountainCar PPO | freeze | 4 | 37.2% | 70.1% | 1.2% | 45.1% | 5.87% | 0.58% |
| MountainCar PPO | test | 13 | 21.9% | 68.2% | 0.0% | 44.7% | 6.00% | 0.75% |
| MountainCar PPO | llm-judge | 44 | 44.9% | 70.8% | 42.6% | 45.9% | 0.78% | 0.94% |
| MountainCar PPO | steer-test | 8 | 67.7% | 71.9% | 37.1% | 42.4% | 35.84% | 5.80% |
| MountainCar PPO | score | 4 | 56.0% | 70.1% | 48.5% | 45.1% | 17.06% | 0.75% |
| MountainCar PPO | llm-score | 2 | 37.0% | 68.4% | 7.0% | 45.3% | 5.94% | 0.43% |
| PointMass | pilot | 34 | 39.4% | 58.5% | 21.8% | 23.0% | 5.61% | 1.18% |
| PointMass | controls | 10 | 29.1% | 58.1% | 18.8% | 22.8% | 5.89% | 0.83% |
| PointMass | discovery | 71 | 35.7% | 58.0% | 19.4% | 22.8% | 5.86% | 1.04% |
| PointMass | validation | 37 | 38.9% | 59.0% | 16.0% | 23.4% | 5.94% | 1.00% |
| PointMass | fit | 6 | 34.5% | 58.9% | 13.7% | 24.1% | 10.17% | 0.72% |
| PointMass | steer-discovery | 5 | 37.0% | 60.7% | 14.8% | 22.8% | 29.89% | 3.84% |
| PointMass | llm-write | 142 | 67.7% | 72.6% | 72.5% | 63.6% | 0.50% | 1.14% |
| PointMass | llm-calibrate | 37 | 72.8% | 74.8% | 29.4% | 54.0% | 0.42% | 0.84% |
| PointMass | freeze | 7 | 62.3% | 84.9% | 65.6% | 49.4% | 5.77% | 0.75% |
| PointMass | test | 94 | 76.0% | 77.7% | 56.1% | 32.9% | 5.23% | 1.04% |
| PointMass | llm-judge | 306 | 66.3% | 87.8% | 73.1% | 54.0% | 0.40% | 1.00% |
| PointMass | steer-test | 111 | 83.0% | 87.4% | 74.8% | 43.9% | 27.16% | 6.51% |
| PointMass | score | 10 | 95.3% | 86.9% | 81.8% | 52.1% | 17.45% | 1.00% |
| PointMass | llm-score | 3 | 46.8% | 75.5% | 60.3% | 53.1% | 4.13% | 0.70% |
| Swimmer | pilot | 36 | 52.5% | 91.6% | 69.6% | 59.6% | 5.10% | 1.03% |
| Swimmer | controls | 10 | 46.5% | 89.8% | 74.0% | 62.1% | 5.15% | 0.74% |
| Swimmer | discovery | 59 | 53.4% | 87.6% | 72.9% | 61.5% | 5.67% | 0.88% |
| Swimmer | validation | 31 | 55.1% | 87.7% | 71.8% | 61.4% | 5.83% | 0.85% |
| Swimmer | fit | 6 | 54.4% | 88.0% | 72.7% | 61.6% | 9.63% | 0.65% |
| Swimmer | steer-discovery | 4 | 69.7% | 89.3% | 79.8% | 61.4% | 22.61% | 2.79% |
| Swimmer | llm-write | 202 | 44.9% | 76.5% | 58.6% | 58.3% | 0.19% | 0.93% |
| Swimmer | llm-calibrate | 5 | 41.3% | 78.1% | 43.8% | 59.6% | 1.73% | 0.73% |
| Swimmer | freeze | 5 | 46.5% | 80.8% | 21.0% | 53.6% | 5.66% | 0.62% |
| Swimmer | test | 58 | 42.3% | 66.4% | 21.6% | 33.4% | 5.63% | 0.87% |
| Swimmer | llm-judge | 76 | 65.0% | 76.0% | 74.0% | 54.4% | 0.49% | 0.95% |
| Swimmer | steer-test | 48 | 76.8% | 76.4% | 63.9% | 52.8% | 28.37% | 5.88% |
| Swimmer | score | 7 | 68.6% | 76.4% | 71.0% | 56.8% | 22.27% | 0.85% |
| Swimmer | llm-score | 2 | 36.0% | 75.4% | 46.5% | 56.8% | 5.66% | 0.48% |
| Hopper | pilot | 35 | 47.3% | 79.7% | 89.8% | 70.9% | 5.65% | 1.07% |
| Hopper | controls | 5 | 52.4% | 78.4% | 67.0% | 70.6% | 4.82% | 0.61% |
| Hopper | discovery | 80 | 46.2% | 65.2% | 23.0% | 33.9% | 5.71% | 0.92% |
| Hopper | validation | 45 | 71.2% | 71.6% | 52.2% | 48.6% | 5.81% | 0.89% |
| Hopper | fit | 11 | 90.0% | 76.7% | 49.5% | 53.5% | 14.42% | 0.96% |
| Hopper | steer-discovery | 7 | 90.3% | 81.1% | 82.1% | 56.1% | 20.89% | 3.67% |
| Hopper | llm-write | 398 | 53.2% | 83.6% | 95.4% | 74.3% | 0.25% | 1.21% |
| Hopper | llm-calibrate | 7 | 68.0% | 91.9% | 96.0% | 62.0% | 1.18% | 0.78% |
| Hopper | freeze | 8 | 51.2% | 92.7% | 81.9% | 59.3% | 5.68% | 0.72% |
| Hopper | test | 86 | 59.7% | 84.7% | 70.1% | 44.0% | 5.76% | 0.92% |
| Hopper | llm-judge | 255 | 50.3% | 84.6% | 53.3% | 43.3% | 0.49% | 1.19% |
| Hopper | steer-test | 41 | 78.1% | 85.4% | 65.2% | 47.6% | 28.58% | 5.88% |
| Hopper | score | 26 | 77.5% | 89.8% | 42.1% | 42.8% | 25.20% | 1.18% |
| Hopper | llm-score | 3 | 38.6% | 55.4% | 26.3% | 38.6% | 5.37% | 0.82% |
| BipedalWalker | pilot | 42 | 54.5% | 96.9% | 95.6% | 77.4% | 5.80% | 1.06% |
| BipedalWalker | controls | 8 | 42.4% | 86.0% | 94.5% | 77.2% | 5.74% | 0.69% |
| BipedalWalker | discovery | 101 | 56.3% | 96.8% | 96.4% | 76.9% | 5.82% | 0.87% |
| BipedalWalker | validation | 54 | 66.7% | 90.5% | 95.9% | 76.7% | 5.85% | 0.85% |
| BipedalWalker | fit | 8 | 69.5% | 77.4% | 97.9% | 77.1% | 13.24% | 0.76% |
| BipedalWalker | steer-discovery | 19 | 80.1% | 85.0% | 97.6% | 76.9% | 17.01% | 3.71% |
| BipedalWalker | llm-write | 77 | 56.3% | 60.7% | 79.0% | 59.2% | 0.45% | 0.96% |
| BipedalWalker | llm-calibrate | 6 | 62.4% | 65.5% | 48.8% | 40.5% | 1.46% | 0.75% |
| BipedalWalker | freeze | 5 | 60.7% | 68.6% | 13.8% | 47.4% | 5.83% | 0.60% |
| BipedalWalker | test | 96 | 35.8% | 56.9% | 23.9% | 23.3% | 5.76% | 0.86% |
| BipedalWalker | llm-judge | 81 | 70.3% | 64.7% | 54.4% | 40.5% | 0.46% | 0.95% |
| BipedalWalker | steer-test | 176 | 61.4% | 58.2% | 40.5% | 29.8% | 29.12% | 6.05% |
| BipedalWalker | llm-score | 2 | 75.0% | 66.7% | 15.0% | 38.6% | 5.75% | 0.51% |
| BipedalWalker | score | 15 | 49.9% | 45.0% | 23.7% | 17.1% | 23.77% | 0.95% |

## Ant snapshot from the archived records

| Phase | Complete | Planned | What it measures |
| --- | ---: | ---: | --- |
| Pilot starts | 32 | 32 | 31 goals reached in saved original trials |
| Discovery starts | 256 | 256 | 251 goals reached in saved original trials |
| Validation starts | 128 | 128 | 124 goals reached in saved original trials |
| Test starts | 256 | 256 | 255 goals reached in saved original trials |
| Paired discovery | 32 | 32 | Choose candidates from alternate goals |
| Qwen discovery replies | 2,048 | 2,048 | Native responses and first rotation, including constants |
| Gemma calibration | 1 | 1 | Synthetic comparisons on validation poses |
| Held-out rule comparison | 128 | 128 | Rotation fits across layers |
| Blinded Gemma panels | 2,048 | 2,048 | One panel per target, including failures |
| Paired steering test | 128 | 128 | Both directions per reset, with matched controls |
| Sensitivity analysis | 1 | 1 | Alternative rules, inputs and random features |

100.0% of Ant writer requests and 100.0% of projected study writer requests are archived.

Latest resource sample at 2026-12-29T18:38:46.004568+00:00. Values below are sample means for the whole computer, including unrelated applications. Missing GPU samples are excluded.

| Phase | Samples | CPU | RAM | GPU | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| startup | 5 | 98.1% | 71.9% | 13.8% | 38.9% |
| write | 544 | 62.7% | 76.5% | 77.1% | 70.0% |
| llm-calibrate | 27 | 50.3% | 82.6% | 24.4% | 44.5% |
| test | 56 | 39.2% | 77.8% | 21.4% | 40.4% |
| llm-judge | 688 | 41.4% | 75.1% | 60.8% | 49.1% |
| score | 108 | 60.0% | 76.8% | 57.7% | 48.0% |
| steer-test | 409 | 47.4% | 75.5% | 58.8% | 48.6% |
| secondary | 87 | 61.1% | 77.2% | 67.0% | 49.1% |
| Most recent samples | 6 | 26.7% | 79.2% | 74.0% | 51.8% |

The following [short Windows measurements](../results/ant-sb3/usage/) isolate local inference. GPU shows the runner's busiest engine. VRAM is the runner's dedicated allocation. CPU and RAM include the model runner, local serving process and study worker. CPU uses total logical capacity. The sum of working sets can count shared pages more than once. These samples do not cover the full run.

| Phase | Start UTC | Seconds | CPU | RAM | GPU | VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| write | 2026-12-29T15:44:19 | 27.0 | 6.4% | 2.2% (0.69 GiB) | 72.5% | 39.6% (3.15 GiB) |
| calibrate | 2026-12-29T16:18:58 | 13.8 | 6.3% | 10.8% (3.39 GiB) | unavailable | 21.9% (1.74 GiB) |
| judge | 2026-12-29T16:42:41 | 26.4 | 6.6% | 11.4% (3.56 GiB) | unavailable | 21.9% (1.74 GiB) |
| judge | 2026-12-29T18:09:34 | 29.8 | 6.2% | 3.1% (0.97 GiB) | unavailable | 21.9% (1.74 GiB) |

The calibrate process GPU counter gave 5 out-of-range readings among 12 samples. We withheld the entire process utilization estimate for that interval. Raw values are retained. VRAM, CPU, RAM and whole-machine readings use separate counters.

The judge process GPU counter gave 3 out-of-range readings among 24 samples. We withheld the entire process utilization estimate for that interval. Raw values are retained. VRAM, CPU, RAM and whole-machine readings use separate counters.

The judge process GPU counter gave 1 out-of-range readings among 27 samples. We withheld the entire process utilization estimate for that interval. Raw values are retained. VRAM, CPU, RAM and whole-machine readings use separate counters.

A separate [Windows counter sample](../results/ant-sb3/timers/) lasted 62.8 seconds. The Gemma process's busiest engine averaged 50.8% over the interval. This uses the cumulative running times at both ends, a different statistic from averaging one-second maxima. CPU uses total capacity. RAM is the working set at the end of the interval.

| Concurrent work | CPU | RAM |
| --- | ---: | ---: |
| judge | 6.57% | 11.38% |
| score | 23.26% | 0.83% |
| steering | 5.92% | 0.88% |

A separate [Windows counter sample](../results/ant-sb3/timers/) lasted 62.7 seconds. The Gemma process's busiest engine averaged 51.2% over the interval. This uses the cumulative running times at both ends, a different statistic from averaging one-second maxima. CPU uses total capacity. RAM is the working set at the end of the interval.

| Concurrent work | CPU | RAM |
| --- | ---: | ---: |
| judge | 6.63% | 11.37% |
| sensitivity | 23.90% | 1.47% |
| steering | 6.06% | 0.88% |

A separate [Windows counter sample](../results/ant-sb3/timers/) lasted 62.5 seconds. GPU utilization is unavailable. Invalid engine counters numbered 1. This uses the cumulative running times at both ends, a different statistic from averaging one-second maxima. CPU uses total capacity. RAM is the working set at the end of the interval.

| Concurrent work | CPU | RAM |
| --- | ---: | ---: |
| judge | 6.58% | 3.12% |

A separate [Windows counter sample](../results/ant-sb3/timers/) lasted 62.7 seconds. The Gemma process's busiest engine averaged 47.9% over the interval. This uses the cumulative running times at both ends, a different statistic from averaging one-second maxima. CPU uses total capacity. RAM is the working set at the end of the interval.

| Concurrent work | CPU | RAM |
| --- | ---: | ---: |
| judge | 6.07% | 3.13% |

A separate [Windows counter sample](../results/ant-sb3/timers/) lasted 62.5 seconds. The Gemma process's busiest engine averaged 56.7% over the interval. The same interval began at 2026-12-29T18:35:57.7898852Z and averaged 21.9% dedicated video memory (1.74 GiB). This uses the cumulative running times at both ends, a different statistic from averaging one-second maxima. CPU uses total capacity. RAM is the working set at the end of the interval.

| Concurrent work | CPU | RAM |
| --- | ---: | ---: |
| judge | 6.62% | 2.82% |

The [single-pair diagnostic](experiments/ant/reader-diagnostic.md) is exploratory. The following rows compare exact-rule accuracy on identical validation pairs.

| Signed field | Rule | Batched | Single | Difference (pp) |
| --- | --- | ---: | ---: | ---: |
| goal_dx | larger | 31.25% | 87.50% | +56.25 |
| goal_dx | smaller | 62.50% | 56.25% | -6.25 |
| goal_dy | larger | 37.50% | 93.75% | +56.25 |
| goal_dy | smaller | 50.00% | 31.25% | -18.75 |
| hip_1 | larger | 62.50% | 56.25% | -6.25 |
| hip_1 | smaller | 37.50% | 25.00% | -12.50 |
| vx | larger | 50.00% | 100.00% | +50.00 |
| vx | smaller | 62.50% | 100.00% | +37.50 |

The [one-pair run](../results/ant-single/) overlapped other work. Its 21 machine samples averaged 45.7% CPU, 79.0% RAM, and 28.5% GPU and 42.2% VRAM.

The diagnostic process sample covered 22.1 seconds with 6.4% CPU, 10.8% RAM, unavailable GPU utilization and 21.8% VRAM.

Qwen 3.5 produced 2,048 of 2,048 discovery replies. 1,024 native and 1,024 control descriptions had all three required fields. Of these, 582 exceeded the requested 60 words by whitespace count. All responses are retained. Format checks do not measure prediction quality. Mean request time was 2.72 seconds, excluding loading and input preparation.

The input audit reconstructed 2,048 writer prompts from 7,470 sampled discovery states. In 981 prompts, adjacent activity bands shared a boundary value. Tied examples can make a proposed response rule ambiguous. The audited prefix included 198 constant targets and 336 targets above their minimum on at most one tenth of the sampled frames. The original selection and tie handling were retained.

The longest validation pose repeated across an eight-pair text stress check with the longest audited description used 5,764 tokenizer IDs. The local request budget was 8,192 tokens including up to 256 output tokens. This estimate excludes chat formatting and uses the separately released tokenizer.

Across 1,924 samples, mean CPU utilization was 50.9% and mean RAM use was 75.9%. Peak sampled RAM was 30.81 GiB. Mean GPU utilization was 63.2% and mean video memory use was 54.4%. Peak sampled video memory was 6.47 GiB. These readings include other applications and cover only the logged intervals.

Local Gemma 4 calibration failed, leaving the language evidence inconclusive. On 128 synthetic pairs, accuracy was 49.2% for the exact rule, 50.8% for its reversal and 53.1% without a description. Valid predictions numbered 384.

The reader audit checked 48 raw calibration requests. The server reported 5,525 to 5,539 prompt tokens. Gemma chose A on 50.8% of exact, 50.8% of reversed and 50.0% of undescribed comparisons. Always choosing A would also score 50% on this balanced calibration. The validity gates were kept as specified.

Keeping the example order fixed and reversing the exact rule left 122 of 128 answers unchanged. Without a description, the 16 batches yielded 1 distinct answer sequence(s). In 16 batches the answers alternated at every position. This pattern check was added after observing calibration.

In a separate exploratory check, the same reader received one pair per request. Exact accuracy was 68.8% (+19.5 percentage points relative to batching), reversed accuracy was 18.8% and accuracy without a rule was 39.84%. Reversing the rule changed 74 answers versus 6 with batching. The single-pair reader failed the same thresholds. This diagnostic leaves the original language result inconclusive.

With one pair, Gemma chose A on 54.7% of exact, 54.7% of reversed and 27.3% of undescribed pairs. Invalid positions numbered 0 in this diagnostic. The same poses were used. Prompt length, answer length and the position of each comparison changed together.

All checkpoints are pretrained. No hosted inference or GPU rental charges were incurred. Electricity is unmetered. The [run matrix](runs.md) lists the remaining models and circuits. See the [local monitor](http://127.0.0.1:18436/) for live progress.
<!-- end-measured-progress -->

2026-12-30 04:19:14 UTC · The [MountainCar replay](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ars-replay.html) can now jump to each reversal. The [slope correction and wall check](reviews/37-ars-circuit.md#opening-slope-and-recorded-reversals) use the existing paths. The original measurements, selection and stage count are unchanged. The deeper MountainCar study remains next. No training or assessment is running.

2026-12-30 04:06:28 UTC · The [release comparison](experiments/film-release/experiment.md) reuses the saved Ant trajectories. The hip angles can exchange order after the last edit. The illustrated leftward gap shrinks although it grows on average. [Check both poses](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-hip) or inspect the [geometry and stopping checks](reviews/38-ant-release.md). No new model run, paid inference, or extra stage of the controller matrix was required.

2026-12-30 03:46:06 UTC · The [first circuit assessment](experiments/ars-circuit/experiment.md) passed after the [public freeze](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/e9624a1e). The replacement matched arrivals and intervention signs but amplified the delay. [Replay every matched visit](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ars-replay.html). The source of assessment uncertainty is new resets in one checkpoint. A deeper PPO controller with two hidden layers comes next.

2026-12-30 03:31:59 UTC · The [shallow MountainCar curve](experiments/ars-circuit/experiment.md) has a frozen selection. Its effects agree in sign but differ substantially in magnitude on validation. The first restart check failed because the simulator stores more precision than it exposes to the controller. [The fix](reviews/37-ars-circuit.md#first-restart-check-stopped-the-run) reproduced all pre-existing fit and path digests before validation restarted. Assessment follows public verification of the frozen inputs.

2026-12-30 03:12:05 UTC · The [seven-policy comparison](runs.md) now includes the [last walker](experiments/walker/experiment.md), with all signed replacements checked. Both swaps had a positive mean [projection along the donor direction](reviews/independent-causal-claims.md), with no increase in mean speed across the remaining trip. The language reader failed its calibration for every controller. No policy weights changed. Next is the first circuit test in the shallow MountainCar controller.

2026-12-30 02:57:56 UTC · Walker’s [held-out sample](../results/transfer/walker/test/archive.json) and [independent reader audit](../results/transfer/walker/audit/reader.json) are complete. The [field diagnostic](../results/rule-fields/walker/summary.json) has an interval that includes zero. The local language runs are finished, the temporary inference server was stopped, and only byte-identical scratch copies of the original weights were removed. The paired edits and rule scoring use the CPU. The [resource table](#study-coverage) distinguishes these jobs from whole-machine utilization.

2026-12-30 02:48:36 UTC · The [filmed command readout](../docs/video-evidence.md#what-changed-inside-the-controller) compares the original, random and held actions at the first shared input and shows subsequent feedback. [All recorded starts](../docs/film-commands.svg) reveal which motor changes are typical of the individual examples. No new controller inference was needed for these annotations.

2026-12-30 02:28:37 UTC · Walker’s [Qwen inventory](../results/transfer/walker/language/frozen.json), [intervention plan](../results/transfer/walker/freeze.json) and [field selections](../results/rule-fields/walker/freeze.json) were frozen before final evaluation. [Gemma failed calibration](../results/transfer/walker/language/calibrate/calibration.json). The held-out comparison remains descriptive. Next, check the two public manifests and test the untouched policy before intervention and scoring. [Run matrix](runs.md).

2026-12-30 02:24:27 UTC · Both planned [Hopper speed tests](experiments/hopper-hold/experiment.md) passed. The [independent audit](../results/hopper-hold/audit.json) checked the displacement calculation. The [film](../docs/hopper-speed.mp4) shows a median-nearest trip. Some individual peers moved faster than the selected neurons on every start, so the control average conceals useful variation. See the [run matrix](runs.md) for active stages and hardware measurements. No policy was retrained.

2026-12-30 02:06:07 UTC · The [Hopper study](experiments/hopper/experiment.md) has been checked and published. Local Qwen is writing Walker’s hypotheses from discovery. Before the new [Hopper sustained comparison](hopper-hold-protocol.md), publish and match the [controller, peer lists and streams](../results/hopper-hold/freeze.json). These are separate from Walker and the later circuit phase.

2026-12-30 01:52:21 UTC · Hopper’s [held-out comparison](experiments/hopper/experiment.md) and [audit](reviews/24-forward-motion.md#hopper-held-out-checks) are complete. Trees favored native neurons. Neither single swap produced a clear gain in speed over the rest of the trip. Sustained suppression did increase speed on these selected trial segments. The language check was inconclusive. The [activity chart](../docs/hopper-activity.svg) shows why even a repeatable response can disappear from a prompt. Walker’s local writer, reader calibration and frozen selection come next, before its test. No policy was retrained.

2026-12-30 01:28 UTC · The [discovery examples](../docs/writer-evidence.md) now let a reader check Qwen’s claims alongside the recorded responses. The Ant foot example contains a counterexample to a simple sign rule within the prompt itself. The [review](reviews/33-description-evidence.md) separates prompt inspection, prediction on new trips and intervention. Hopper’s local Gemma comparison is running. Walker is next. Policy weights remain frozen.

2026-12-30 01:10:58 UTC · Published the [four-chapter comparison](../docs/replay.md#a-clip-for-each-strength-and-warm-up) of both starting histories and hold strengths, including a weaker-dose counterexample. Hopper passed its held-out replay audit. The next comparison tests its fixed intervention candidates, mathematical rules and frozen descriptions. Gemma failed validation, so the language comparison remains inconclusive.

2026-12-30 01:01:09 UTC · Hopper writing is complete. The [validation reader](../results/transfer/hopper/language/calibrate/calibration.json) failed the calibration criterion. Preserve that negative result. Freeze both inventories and verify the published snapshots against a clean checkout before starting the held-out comparison. No policy weights changed.

2026-12-30 00:54:55 UTC · The [new target switch](experiments/foot-goal/experiment.md) supported opposite mean changes for the same foot in the two directions and exceeded both control families. This is a whole-gait effect with a large imposed activation. [Replays](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html) preserve both warm-ups. Hopper writing continues locally and the next step is to freeze the calibration and field choices before opening new Hopper test starts.

2026-12-30 00:40:59 UTC · Specified the [matched target test](foot-goal-protocol.md) before generating any new rollouts. The previous all-angle starts motivated both the question and the two directions. Local Qwen writing for Hopper continues independently.

2026-12-30 00:31:16 UTC · The [Ant replay viewer](../docs/replay.md) covers every recorded start in both movement studies. A [separate geometric calculation](../results/ant-replay/audit.json) checked the exported poses and the measured contrasts. Full-circle trials can reverse the foot effect seen in the selected video. These are new views of existing outcomes. Local Qwen writing for Hopper continues. No additional policy runs entered the gallery.

2026-12-30 00:13:41 UTC · The [walker discovery and validation](experiments/walker/experiment.md) replays each included a fall. The mathematical inventory now covers all planned controllers. The [early-gait screen](../results/transfer/walker/edits/discovery/summary.json) selected candidates for later testing. Neither that screen nor fitting a rule is a held-out test. The next comparison needs the Hopper writer, reader calibration and frozen inputs. Both remaining test sets are unopened.

2026-12-30 00:03:22 UTC · The [video guide](../README.md#how-typical-was-the-ending) now distinguishes the finishing time of the filmed robot from the distribution of finishing times on the paired replication starts. All matched random directions enter the aggregate. The [checks](reviews/30-film-arrivals.md) use the saved poses and the original time limit. There is no new policy evaluation or change to the movement criteria. Hopper descriptions and Walker discovery continue locally outside this snapshot.

2026-12-29 23:57:02 UTC · BipedalWalker finished every pilot while [both controls](experiments/walker/experiment.md) failed on those same terrains. Discovery and validation use new terrain seeds. The intervention screen will match early gait states on torso and joint angles and require a contact change. Independent Hopper writing continues.

2026-12-29 23:53:44 UTC · The [BipedalWalker pilot](experiments/walker/experiment.md) passed both the library comparison and the independent physical checks. Next replay those same starts with passive and random controls. The Hopper writer is running locally on the GPU. Its partial prompts and responses stay out of this snapshot until the batch is complete.

2026-12-29 23:37:09 UTC · [Swimmer](experiments/swimmer/experiment.md) completed all comparisons. Individual responses were easier to predict with short trees than rotated mixtures. Both selected swaps sped up the initial motion without a clear longer-term speed gain. Gemma failed calibration and the [prospective observation test](experiments/rule-fields/experiment.md) missed its target. [Hopper](experiments/hopper/experiment.md) completed discovery, validation and the intervention screen. Its local language study comes next. The [sampling audit](experiments/activity-sampling/experiment.md) preserves the primary masks and identifies activity outside the sampled frames.

2026-12-29 23:17:14 UTC · Swimmer’s [Qwen inventory](../results/transfer/swimmer/language/frozen.json) and [observation choices](../results/rule-fields/swimmer/freeze.json) are locked. Gemma [failed calibration](../results/transfer/swimmer/language/calibrate/calibration.json). The language test will remain inconclusive. The [physical readout audit](reviews/28-transfer-motion.md) now checks the short motor response and the resulting motion separately for completed transfer policies.

2026-12-29 23:16:16 UTC · [Hopper controls](../results/transfer/hopper/controls/summary.json) completed. The trained controller moved faster than both controls and stayed upright, while every control trial ended in a fall. The [state audit](../results/transfer/hopper/audit/controls.json) includes the terminal observations. Next come discovery and validation. Swimmer has a complete local writer inventory and is being checked separately.

2026-12-29 23:10:55 UTC · [Hopper](experiments/hopper/experiment.md) passed its intact replay and [offline check](../results/transfer/hopper/audit/pilot.json) before the paired controls. The Swimmer writer is continuing on the same local checkpoints from a verified SSD copy after timeouts loading the original files. The [video guide](../README.md#how-to-watch-the-ant-clips) now links directly to the recorded trial and the [interactive clocks](reviews/26-video-captions.md#replaying-the-filmed-outcomes) distinguish arrivals from timeouts.

2026-12-29 22:52:06 UTC · The [field comparison](experiments/rule-fields/experiment.md) covers the earlier checkpoints retrospectively. Both MountainCar policies show predictive variable choices in both bases. In PointMass, using every field equally worked better than the named fields alone. The prospective Swimmer comparison still awaits its independent pairs.

2026-12-29 22:41:45 UTC · PointMass is complete. Its [blind comparison](../results/transfer/pointmass/language/summary.json) shows a small positive native gain, but [failed calibration](../results/transfer/pointmass/language/calibrate/calibration.json) makes the language result inconclusive. The [independent replay](../results/transfer/pointmass/audit/reader.json) recovered the labels and contrasts. Swimmer is running local Qwen descriptions next.

2026-12-29 22:34:05 UTC · Swimmer has completed the [discovery and validation trajectories](experiments/swimmer/experiment.md), [rule fitting](../results/transfer/swimmer/rules/summary.json) and [paired discovery screen](../results/transfer/swimmer/edits/discovery/summary.json). The local Qwen writer follows once PointMass finishes using Gemma. No Swimmer test outcomes have been collected at this checkpoint.

2026-12-29 22:25:31 UTC · The existing Swimmer PPO actor passed its [paired controls](../results/transfer/swimmer/controls/summary.json) and [independent checks](../results/transfer/swimmer/audit/controls.json). Next come discovery and validation trajectories, then numerical prediction and the within-trip screen. The PointMass reader is still running locally.

2026-12-29 22:19:10 UTC · Swimmer passed the [original actor replay](../results/transfer/swimmer/pilot/summary.json) and [state audit](../results/transfer/swimmer/audit/pilot.json). The paired controls follow publication. Local Gemma continues reading the PointMass descriptions.

2026-12-29 22:13:20 UTC · PointMass motion, its matched control checks and the rule comparison are archived. Only its local reader panel is still being evaluated. The [forward-motion checks](reviews/24-forward-motion.md) are ready. Swimmer is the next intact pilot. Its CPU-based environment and reference comparison can overlap the independent PointMass reader. No new checkpoint training or cloud resources.

2026-12-29 22:09:13 UTC · The [PointMass tree score](experiments/pointmass/experiment.md) has an interval spanning zero. The shallower and deeper trees favored different bases. The local Gemma panel continues after a failed validation check, so a language advantage cannot be established. The [matched movement film](../README.md#pointmass--controlled-test-at-one-fixed-target) is independent of those labels. The next policy is the archived Swimmer PPO. It has a forward speed objective and receives a time feature.

2026-12-29 22:08:39 UTC · PointMass passed the [directional hold comparison](experiments/point-hold/experiment.md) on new starts. Most controls also moved the mass. The result concerns direction. The [one-decision test](experiments/pointmass/experiment.md) yielded a positive command contrast for one candidate and an inconclusive one for the other. The local reader and rule comparisons are still separate. No controller was trained.

2026-12-29 21:56:45 UTC · The [video gallery](../README.md#steering-videos-by-strength-of-evidence) now orders clips by evidence for each stated effect. The [display rule](../docs/video-evidence.md) is retrospective. No statistical result changed. The combined Ant film follows the same order, with the original clips preserved. PointMass interventions and reader evaluation use the previously frozen study inputs.

2026-12-29 21:49:04 UTC · The published Ant films passed desktop, mobile, frame, chapter and file checks. The PointMass [held-out task](experiments/pointmass/experiment.md) passed after the same validation freeze was recovered from both archives. [Direction choices](experiments/point-hold/experiment.md) are frozen separately. Local Gemma scoring and command comparisons use the same checkpoint and separate fixed inputs. Controller training and paid inference remain zero. Swimmer is next.

2026-12-29 21:36:31 UTC · Ant posture replication, both failed tests, new directions, kinematic checks and movies are complete. The [gallery](../README.md#more-ant-neurons-in-motion) links every film, its original poses and the combined edit. Local PointMass writing and [amended calibration](amendment-02.md) are complete. Gemma missed the required accuracy. Keep the language claim inconclusive. The next step is to verify the published freeze before opening any PointMass test data. No controller training or paid inference.

2026-12-29 21:16:34 UTC · Completed and independently reproduced the Ant posture screen. The frozen selection includes natural-range settings and intentionally high interventions. Replication will compare them with intact, sham, pulse, halfway, peer and matched-direction controls on fresh starts. The full-circle assessment follows separately.

2026-12-29 21:04:04 UTC · The Ant identity pilot passed in every hidden layer. Independent world-space endpoints and the analytical calculation agreed to floating-point precision. Next is the full screen for additional videos. The PointMass writer continues locally. Its current snapshot covers part of the planned explanations and includes a separate process measurement.

2026-12-29 20:56:38 UTC · Additional Ant films are the immediate priority. The added protocol distinguishes torso posture, joint motion and whole-body flight. PointMass explanation writing is running locally on the GPU. The two PointMass bundles passed independent download and per-episode verification. No paid inference or policy training.

2026-12-29 20:52:44 UTC · Both PointMass trajectory archives now match their local SHA-256 digests on GitHub and the Hub. Downloaded discovery independently and checked every episode in the archive. The next priority is an additional Ant study of visually distinct effects. Local PointMass explanations will proceed in parallel on a different resource.

2026-12-29 20:49:34 UTC · PointMass discovery and validation passed independent state and reward checks. Fitted the numerical descriptions and screened units for the matched-state experiment. The next stages are local Qwen descriptions and a separate sustained-direction screen. No controller was trained. The first public ZIP was verified on GitHub but skipped on the Hub. Its absence triggered a failed digest check, so the archive mirror is being verified separately.

2026-12-29 20:37:04 UTC · PointMass · [control checks](reviews/21-pointmass.md) passed for reference, static and uniform commands. All three arms have the same horizon. The discovery and validation splits come next. The existing intervention test will swap responses at matched radial states. A separate prospective follow-up will test sustained edits using different starts.

2026-12-29 20:34:53 UTC · The [PointMass pilot](experiments/pointmass/experiment.md) reproduced every motor and hidden response of the reference implementation and reached the target from every pilot start. The next phase uses those same resets for zero and uniform actions, before any candidate selection or language inference.

2026-12-29 20:32:09 UTC · PointMass · [reward and observation checks](reviews/21-pointmass.md) cover each step, including paired rewards with the same sum. Qualification starts with the unmodified DDPG pilot. The adapter distinguishes entering the target from staying inside it.

2026-12-29 20:28:51 UTC · The [PPO neuron comparison](experiments/car-ppo/experiment.md) has finished. The [policy comparison](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#policies) keeps the signs and uncertainty for every controller. Gemma’s native gain interval includes zero and its calibration failed. Next comes the pretrained [PointMass controller](controller-sources.md) and its original-library pilot. The later circuit starts remain reserved.

2026-12-29 20:23:13 UTC · MountainCar PPO · [test review](reviews/19-car-ppo.md). All natural test trips reached the flag. Both candidate swaps affected the next push. Short trees predicted random mixtures slightly better overall. The [direction diagnostic](experiments/car-ppo/direction.md) includes accurate and reversed Qwen claims. Blind reading continues locally. The next controller is PointMass.

2026-12-29 20:17:48 UTC · MountainCar PPO · [pre-test review](reviews/19-car-ppo.md). Local Gemma failed validation. All of its subsequent blind predictions must carry that limitation. A [literal velocity check](experiments/car-ppo/direction.md) examines a narrower, explicitly identified set of Qwen claims. The policy test remains unopened at this snapshot.

2026-12-29 20:11:09 UTC · The [MountainCar film and sustained comparisons](experiments/car-hold/experiment.md) are ready. The additional controls were designed after viewing the original delay. The [PPO writer](experiments/car-ppo/experiment.md) has finished locally. Next come reader calibration and a pre-test freeze, followed by new starts and blind scoring. No new controller was trained. Time estimates use observed local inference speeds and exclude service interruptions.

2026-12-29 20:00:09 UTC · MountainCar PPO · [natural data and rules](experiments/car-ppo/experiment.md) complete through validation. The test stays closed during Qwen writing and Gemma calibration. The [ARS replay](experiments/car-hold/experiment.md) matched both directions and the independent physical checks. Duration-matched ARS controls follow.

2026-12-29 19:53:55 UTC · MountainCar PPO · [zero and random controls](experiments/car-ppo/experiment.md) all timed out. The same starts succeeded under the actor. Discovery, validation and numerical rules follow. ARS replay runs separately with its original policy and simulator version.

2026-12-29 19:50:49 UTC · MountainCar PPO · [intact pilot](experiments/car-ppo/experiment.md) and [independent review](reviews/19-car-ppo.md) complete. Policy and physical checks passed. Next run the same starts with zero and uniform commands. [Additional ARS control design](car-hold-protocol.md) precedes any new sustained-control outcomes.

2026-12-29 19:47:08 UTC · Ant movies and explanatory tables · [the gallery](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#films) uses the median rule with a synchronized original and random control. All clips passed local Chrome decoding, seek and inventory tests. [Yaw sensitivity](experiments/ant-hold/experiment.md#do-the-directions-persist-around-the-full-circle) preserves the sector finding. The next policy is MountainCar PPO.

2026-12-29 19:34:49 UTC · Ant sustained interventions · [full-circle check](experiments/ant-hold/experiment.md) complete. Lost progress persisted. Average signed turning and lateral motion were uncertain. Synchronized videos use the frozen illustration rule and all measured poses.

2026-12-29 19:32:27 UTC · Ant sustained interventions · [replication](experiments/ant-hold/experiment.md) passed for each selected effect. The [independent calculation](reviews/18-ant-holds.md) confirms the decisions. Turning also accompanies lost progress. Next check the held values with uniformly sampled target bearings.

2026-12-29 19:28:10 UTC · Ant sustained interventions · [selection frozen](../results/ant-hold/freeze.json) before replication. All screened motions have an eligible choice. See the [discovery table](experiments/ant-hold/experiment.md) and [design review](reviews/17-ant-clamp-design.md). The screen is exploratory.

2026-12-29 19:20:08 UTC · The [sustained pilot](../results/ant-hold/pilot/summary.json) passed the four-layer identity and norm checks. An independent quaternion conversion agreed with the measured torso rotations. The [pilot review](reviews/17-ant-clamp-design.md) notes unstable edited arms. The dashboard now counts completed screening blocks and later fresh resets.

2026-12-29 19:18:17 UTC · The additional [sustained Ant protocol](ant-clamp-protocol.md) is archived. [Synthetic tests](../tests/test_sustained.py) passed. The [simulator pilot and all-unit screen](../docs/ant-holds.md) come before any new held-out comparisons. The published overall progress count tracks the original roster separately from this supplemental experiment.

2026-12-29 19:09:49 UTC · The [MountainCar ARS neuron study](experiments/car-ars/experiment.md) finished. Its [independent review](reviews/16-car-ars.md) verified the matched-pair motor result and found opposite outcomes for two literal language predictions. The next priority is a separate Ant study of sustained interventions with matched controls and motion videos. The original Ant test, its negative result, the rest of the controller roster and the reserved circuit splits stay intact.

2026-12-29 19:02:30 UTC · Gemma [failed calibration](../results/transfer/car-ars/language/calibrate/calibration.json) despite valid answer formats. The [manual check](reviews/16-car-ars.md) recovered the answer key from the printed observations. Numerical and causal comparisons remain independent. [The lock](../results/transfer/car-ars/freeze.json) precedes test trials. Test runs follow after verification on both hosts.

2026-12-29 18:58:52 UTC · All [MountainCar ARS writer requests](../results/transfer/car-ars/language/write/) finished. The [first sample](../results/transfer/car-ars/language/write/0000.json) contains a wrong direction. The [prespecified exploratory check](experiments/car-ars/direction.md) uses exact opposite-velocity pairs to evaluate the unqualified sign rules separately. The [replay](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#transfer) connects the original observation to the motor and the paired pilot positions. Gemma calibration is next.

2026-12-29 18:54:19 UTC · The [MountainCar ARS discovery stage](experiments/car-ars/experiment.md) has finished. All fitted units varied. Every [scheduled discovery trip](../results/transfer/car-ars/edits/discovery/summary.json) supplied a match. The [selection review](reviews/16-car-ars.md) records why the winner needs a new sample. The next steps are local Qwen descriptions, Gemma calibration and a pre-test freeze.

2026-12-29 18:51:32 UTC · Neither [MountainCar control](experiments/car-ars/experiment.md) reached the flag. All paired contrasts agreed, so the bootstrap interval has zero width. The [review](reviews/16-car-ars.md) explains the uncertainty. The next steps are discovery, validation and the first comparison of donor responses at similar positions on opposite passes.

2026-12-29 18:49:47 UTC · [MountainCar ARS](experiments/car-ars/experiment.md) passed intact replay, including the independent physics check. See the [pilot review](reviews/16-car-ars.md) for what the reference comparison can establish. The paired zero and random commands follow this pilot.

2026-12-29 · [Ant neuron studies complete](summary.md). The [blind reader audit](../results/ant-sb3/audit/blind.json) reproduced the language scores. Nearly every answer sequence matched the no-description control. Calibration failed and the score gain over shuffling was uncertain. The [reader review](reviews/15-ant-language.md) distinguishes this measurement failure from the positive numerical result and the negative steering test. Next comes the smallest fixed-goal policy, MountainCar ARS, with an intact pilot before its controls. The current projection above covers language calls only. All other controllers and circuits use previously trained weights.

2026-12-29 · [H3 complete](summary.md#h3--paired-intervention-test). Several candidates passed the sign prediction comparison. None passed all steering criteria. The held destination produced a clear shift at the later horizon, with weak sensitivity at the registered endpoint. [Reconstruction and limitations](reviews/13-steering.md) cover both controls and the paired intervals. The remaining Ant run is Gemma’s blinded reading. The six other policies have tested simulators and a [transfer pipeline](../docs/transfer.md) awaiting their intact pilots. The next step is offline verification once every reader panel is available. The workload estimate above refers only to the outstanding Ant reading time.

2026-12-29 · [Sensitivity analysis complete](summary.md#secondary-rule-comparisons). Short trees and formulas favored native neurons over rotations. Linear fits tied. In the first layer, untrained rectified features were easier to predict than the learned ones. The [verification](reviews/12-sensitivity.md) separates these comparisons. The steering and language runs continue. During these runs we also checked the [transfer simulators](../docs/transfer.md) using fixed commands. Reusing the Box2D world broke the initial replay test. A fresh world on each replay fixed it. Transfer policies are still awaiting their own pilot tests.

2026-12-29 · [H1 passed its primary test and practical threshold](summary.md#h1--individual-neurons-versus-rotations). The independent calculation reproduced the estimate. A [post-hoc influence check](reviews/11-neuron-prediction.md) found concentrated last-layer error on the missed trip. All single-start deletion estimates still favor native neurons overall. No original data were discarded. The next comparison changes the rule family and tests untrained features. The paired steering and blinded reading workers continue independently.

2026-12-29 · Three concurrent tasks follow the successful goal test. The numerical worker fits separate short trees to random rotations. The steering worker replays saved body states under both goal assignments and matched interventions. The Gemma worker reads the locked descriptions and unseen pairs. The counters above are saved work only. No incomplete confirmatory score is interpreted. The [live monitor](http://127.0.0.1:18436/) can be ahead of this snapshot. No new controller was trained.

2026-12-29 · The [locked goal-use test](summary.md#locked-goal-reaching-check) passed. Every actor trajectory and the comparisons against the three control arms were checked. See the [failure case and interpretation](reviews/09-goal-use.md). The next evaluations compare tree predictions on the frozen neurons with random rotations and read the complete Gemma panel. The separate paired steering test and sensitivity studies use their own inputs.

2026-12-29 · [Single-pair validation](experiments/ant/reader-diagnostic.md) finished during simulator evaluation. Reversal sensitivity improved, but the original accuracy and no-description thresholds were missed. The prespecified stopping rule for the exploratory diagnostic excludes an additional single-pair held-out panel. The registered eight-pair panel still proceeds.

2026-12-29 · The [Ant lock](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/ant-lock-v1) passed [clean replay](../results/ant-sb3/audit/lock.json). The Hub checksum agreed. The held-out test began with the intact policy, followed by zero, random and shuffled-goal controls on matching starts. The [single-pair diagnostic](experiments/ant/reader-diagnostic.md) uses only validation material. The next check is completion of the full control set. Timing in the ledger above covers the last published snapshot.

2026-12-29 · [Gemma calibration failed](../results/ant-sb3/audit/calibration.json). The reader rarely changed its choice when given the opposite rule. The registered text outcome remains inconclusive. All underlying prediction pairs and calibration responses are preserved. The next steps at this milestone are archiving the discovery manifest, checking it from a clean Git snapshot, and evaluating the untouched policy and independent comparisons.

2026-12-29 · [Ant descriptions frozen](../results/ant-sb3/language/frozen.json). The [complete audit](../results/ant-sb3/audit/writer-complete.json) reconstructed every request. It includes both the native neurons and the matched control panel. [Windows process measurements](../results/ant-sb3/usage/) supplement the whole-machine data. The next step at this milestone is reader calibration on validation observations before access to test outcomes.

2026-12-29 · Verified [archive metadata and policy tensor shapes](controller-sources.md) for all later actors while the Ant writer continued. The [source inventory](../results/sources/transfer.json) separates upstream training and evaluation from this study. No observations have been sent to the later policies. Their local replay, normalization and simulator equivalence tests remain pending.

2026-12-29 · Published [Farama's GoalReachAnt](https://huggingface.co/BurnyCoder/GoalReachAnt/tree/70fa37e7162f2dd750f16b9b4c56c3673b9b6106) as a separate model alongside the [study dataset](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability). A [fresh download](../results/reference/hub-download.json) matched the original ZIP and all deterministic tensors. The standalone example reproduced the corrected pilot actions and the first trip. The older archive used in the original SB3 comparison has a different decision count. These checks cover separate archives and are not independent samples of policy quality. Qwen's discovery run continued during the upload.

2026-12-29 · Local Qwen 3.5 resumed on the corrected actor data. The [archived writer responses](../results/ant-sb3/language/write/) use discovery inputs. Responses are standardized before presentation to the writer. Raw fitted activations stay in the original units. The [snapshot](summary.md) reports saved coverage and machine-wide samples. See the [local monitor](http://127.0.0.1:18436/) for the current queue. Gemma 4 has yet to judge these descriptions. No blind results are available.

2026-12-29 · [Verified actor](../results/reference/), [fitted mathematical rules](../results/ant-sb3/rules/) and [steering discovery](../results/ant-sb3/steering/discovery/summary.json) complete. See the [regenerated report](summary.md) and [independent review](reviews/05-corrected.md). The language pass uses the corrected data, starting with Qwen. Gemma calibration, the locked comparison and the independent steering test remain pending. No new policy training or external inference is involved.

2026-12-29 · Corrected [discovery](../results/ant-sb3/discovery/summary.json) and [validation](../results/ant-sb3/validation/summary.json) trajectories complete. Recomputed original first arrivals, offsets and reward sums with the [independent trip check](../scripts/audit_trips.py). The corrected controller is the only one used going forward. The remaining six controllers and locked Ant tests have not run. The [reference protocol](../docs/reference.md) and [paired pilot](summary.md) explain the checks.

2026-12-29 · [Both reference comparisons](../results/reference/) passed. [Corrected pilot](../results/ant-sb3/pilot/summary.json) and [paired engineering replay](../results/ant-sb3/steering/pilot/summary.json) complete. The [generated summary](summary.md) compares the historical and corrected actors on every archived action. Only the corrected data qualify for further analysis. Rerun discovery, validation, fitting and Qwen before any test. Prior entries below describe the historical version.

2026-12-29 · [Reference correction](amendment-01.md). The Qwen discovery writer was stopped after an expanded action check exceeded the prospective tolerance. Its [partial replies](../results/ant/language/write/) describe retired data. Rerun the early phases under a new result root after independent SB3 and Farama comparisons. The frozen hypotheses and thresholds are unchanged.

2026-12-29 · Local inference retry succeeded. The [Ollama pilot](../results/ant/language/pilot-ollama/) used the same Qwen checkpoint and revised shared coordinate description. [Timing and sampled system consumption](summary.md) include a long initial call. The [engineering review](reviews/03-engineering.md) separates data consistency from scientific findings. Next comes the full Qwen discovery pass, then Gemma calibration. The locked test is still unopened. No remote inference or rental costs were incurred.

2026-12-29 · [Discovery](../results/ant/discovery/summary.json), [validation](../results/ant/validation/summary.json), [native rules](../results/ant/rules/) and [paired discovery](../results/ant/steering/discovery/summary.json) completed. The [first Qwen pilot](../results/ant/language/pilot/) produced complete JSON answers. No model was trained. The first server subsequently exited and its executable was no longer present. The retry uses the installed local Ollama runtime and the same weights. The test splits remain sealed. See [the decision log](experiments/ant/learnings.md).

2026-12-29 · Protocol stage. No model has been executed. Seven pretrained controllers await evaluation. Ant is first. No agent training, hosted inference or cloud GPU rental is planned. See the [run matrix](runs.md) for the projected workload. Time and actual resource use will be measured in the engineering pilot.

2026-12-29 · Implementation stage. Published [prereg-v1](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/prereg-v1), the Ant adapter, experiment entry point, tests, draft and explorer. Both local text checkpoints are on disk. Initial tests identified a missing rendering dependency, a symbolic-rule broadcast error and a duplicate archive key. See the [code review](reviews/02-code.md). Next comes the engineering pilot. No held-out trials have been opened.

2026-12-29 · Ant pilot complete. [Pilot results](summary.md) and [raw records](../results/ant/pilot/summary.json) include all starts, the actor and three controls. [Intervention checks](../results/ant/steering/pilot/summary.json) include both directions of the paired replay. All were engineering trials with fixed weights. No locked comparison is complete. Local language inference is being qualified. No rented GPU or hosted service has been used. The initial local model server loaded onto the GPU but stopped responding before a prompt was accepted. Hardware-specific throughput is still unknown.
