# Progress

<!-- measured-progress -->
## Ant snapshot from the archived records

Rules cover 1,024 of the 2,436 planned neurons (42.0%). 0 of 7 policies have completed the neuron comparisons. These counts describe coverage. They do not measure elapsed or remaining compute.

| Phase | Complete | Planned | What it measures |
| --- | ---: | ---: | --- |
| Pilot starts | 32 | 32 | 31 goals reached in saved original trials |
| Discovery starts | 256 | 256 | 251 goals reached in saved original trials |
| Validation starts | 128 | 128 | 124 goals reached in saved original trials |
| Test starts | 0 | 256 | Pending |
| Paired discovery | 32 | 32 | Choose candidates from alternate goals |
| Qwen discovery replies | 1,442 | 2,048 | Native responses and first rotation, including constants |
| Gemma calibration | 0 | 1 | Synthetic comparisons on validation poses |
| Held-out rule comparison | 0 | 128 | Rotation fits across layers |
| Blinded Gemma panels | 0 | 2,048 | One panel per target, including failures |
| Paired steering test | 0 | 128 | Both directions per reset, with matched controls |
| Sensitivity analysis | 0 | 1 | Alternative rules, inputs and random features |

70.4% of Ant writer requests and 29.6% of projected study writer requests are archived. Later policies still require archive qualification.

At the snapshot, the last 30 Qwen calls averaged 2.68 seconds. The remaining 606 calls would take about 0.45 hours at that rate, excluding interruptions.

Latest resource sample at 2026-12-29T15:45:44.558793+00:00. Values below are sample means for the whole computer, including unrelated applications. Missing GPU samples are excluded.

| Phase | Samples | CPU | RAM | GPU | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| startup | 5 | 98.1% | 71.9% | 13.8% | 38.9% |
| write | 389 | 62.5% | 73.8% | 77.1% | 70.2% |
| Most recent samples | 6 | 95.4% | 88.9% | 81.3% | 71.3% |

The following [short Windows measurements](../results/ant-sb3/usage/) isolate local inference. GPU shows the runner's busiest engine. VRAM is the runner's dedicated allocation. CPU and RAM include the model runner, local serving process and study worker. CPU uses total logical capacity. The sum of working sets can count shared pages more than once. These samples do not cover the full run.

| Phase | Start UTC | Seconds | CPU | RAM | GPU | VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| write | 2026-12-29T15:44:19 | 27.0 | 6.4% | 2.2% (0.69 GiB) | 72.5% | 39.6% (3.15 GiB) |

Qwen 3.5 produced 1,442 of 2,048 discovery replies. 1,024 native and 418 control descriptions had all three required fields. Of these, 441 exceeded the requested 60 words by whitespace count. All responses are retained. Format checks do not measure prediction quality. Mean request time was 2.77 seconds, excluding loading and input preparation.

The input audit reconstructed 1,024 writer prompts from 7,470 sampled discovery states. In 882 prompts, adjacent activity bands shared a boundary value. Tied examples can make a proposed response rule ambiguous. The audited prefix included 99 constant targets and 336 targets above their minimum on at most one tenth of the sampled frames. The original selection and tie handling were retained.

The longest validation pose repeated across an eight-pair text stress check with the longest audited description used 5,764 tokenizer IDs. The local request budget was 8,192 tokens including up to 256 output tokens. This estimate excludes chat formatting and uses the separately released tokenizer.

Across 394 samples, mean CPU utilization was 62.9% and mean RAM use was 73.8%. Peak sampled RAM was 30.81 GiB. Mean GPU utilization was 76.2% and mean video memory use was 69.8%. Peak sampled video memory was 6.47 GiB. These readings include other applications and cover only the logged intervals.

All checkpoints are pretrained. No hosted inference or GPU rental charges were incurred. Electricity is unmetered. The [run matrix](runs.md) lists the remaining models and circuits. See the [local monitor](http://127.0.0.1:18436/) for live progress.
<!-- end-measured-progress -->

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
