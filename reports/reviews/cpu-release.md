# Independent CPU verification of the locomotion release

The reference release is [76431cd1](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/76431cd118294ffd0476317aa68fb13922060a46). This is a retrospective check of existing observations. It neither registers new scientific hypotheses nor replaces the original [protocol](../preregistration.md), [amendments](../amendment-01.md), [transfer design](../transfer-protocol.md) or subsequent experiment protocols. We use those documents, source implementations and measurements as evidence. Earlier reviews are excluded as sources for our verdicts.

## What survives the check

The [Ant tree advantage](../../results/cpu-release/readers.json) survives comparison with orthogonal mixtures on held-out starts. The [first-layer comparison](secondary-evidence.md) favors untrained rectified features over the trained responses. Predictability depends on the baseline. This evidence cannot attribute the advantage to reinforcement learning.

The [reader failed calibration](reader-evidence.md). Equal printed inputs can hide different responses on PointMass. Dropping numerically indistinguishable pairs changes the sample and leaves the assigned and shuffled scores close together. This retrospective calculation cannot tell us how a reader would have answered at greater precision. A new measurement would require a fresh panel. Preserve the existing answers and scores.

The [short Ant swaps](../../results/cpu-release/readers.json) do not meet the full steering criterion. The [sustained edits](hold-evidence.md) measure a different intervention and time window. Some change behavior on the tested starts. They do not prove the policy uses a single neuron to implement a natural steering strategy.

The [CPU replays](cpu-replay.md) found no architecture or action discrepancy requiring retraining. The [first attempt](../../results/cpu-release/replay-first-attempt.txt) failed in a different termination mode of the upstream wrapper. The successful check uses continuing mode and compares distance with the original goal. The [replay records](../../results/cpu-release/replay.json) do not cover every state, every possible intervention or another training seed.

## What was checked

| Question | Evidence and limits |
| --- | --- |
| Are the methods attributed correctly? | [Original studies and implementations](literature-evidence.md) distinguish hidden-unit clamps, output edits, intervention timing and comparator choices. We make no priority claim. |
| Do selected actions agree with the checkpoints? | The [design](cpu-replay-design.md) fixes the cases. [Branch errors by controller](../../results/cpu-release/replay.json) include identity and donor swaps. The transfer environment adapters are shared with the study. |
| Are the prediction and explanation scores reproducible? | [Primary comparisons](reader-evidence.md) use stored rotation losses. The fitted rotated trees were unavailable. [Secondary checks](secondary-evidence.md) keep empty sparse panels separate from the scored targets. |
| Do the words identify useful input fields? | The [field and activity checks](fields-evidence.md) reproduce the negative designated Swimmer comparison. Direction is the sign of discovery covariance. Full recordings reveal activity between sampled frames. A reset already at the goal contributes an observation without a motor action. |
| Are videos faithful to the selected trials? | [Clip checks](media-evidence.md) cover file integrity, frame sequences and activation ranges. The [median calculation](hold-evidence.md) exposes the earlier tied examples. [Direct replay links](../../docs/video-evidence.md#tied-examples) keep the filmed and alternative trials accessible. |
| Does the replacement car pass? | [Independent validation and reserved estimates](../../results/cpu-release/circuit.json) recover the locked choice. Both versions arrive reliably on these starts. Suppression delays the replacement more, so a directional pass does not imply the same mechanism. |

### MountainCar calculation

The [checker](../../scripts/recheck_circuit.py) uses the [validation trials](../../results/ars-circuit/validation/trials.json) to rank passing candidates by the registered costs and errors. It checks the [frozen choice](../../results/ars-circuit/freeze.json) before opening the [reserved panel](../../results/ars-circuit/circuit/). It uses the recorded scalar inventories and donor projections. It does not refit the replacement, reconstruct each donor command or measure execution speed.

For each reserved controller, the checker recomputes average absolute error on the original states divided by the full action range. Separately it integrates recorded actions with the [original dynamics](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L114). It verifies bounded commands, first arrival or timeout, action penalties and returns for intact trips, matched suffixes, suppression and the archived velocity perturbations.

For paired arrivals, subtract the upper exact loss probability from the lower exact gain probability. Each [one-sided Clopper–Pearson limit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) uses half the allowed error probability. For response and delay, average both visits within a reset before resampling matched resets. One-sided limits implement the [decision rule](../ars-circuit-protocol.md#outcomes-and-rejection-rule). The two-sided ranges describe variation over starts for this checkpoint.

### Release corrections and reproducibility

The default report build exposed a difference in the low bits of PointMass and Hopper rotations under parallel BLAS reductions. The [exporter](../../src/publication/field_examples.py) now reproduces the original [collection thread setting](../../run.py) just while recovering observations and responses. It retains the full digest check. [Regression tests](../../tests/test_publication_evidence.py) cover this boundary and stale clip IDs. The [paper table generator](../../src/publication/heldout.py) makes room for velocity intervals and uses [repeated headers](https://typst.app/docs/reference/model/table/#definitions-header) on long tables. The original paper layout overprinted its final MountainCar rows.

The study keeps locked code and raw outputs intact. The [sampling clarification](../../docs/rule-fields.md) qualifies the pre-action wording in the frozen code. The rounded film-selection result remains in the historical record. The [current calculation](../../scripts/recheck_holds.py) recovers the first tied observation without rounding a midpoint.

The [publication check](../../scripts/check_cpu_publication.py) compares the explorer with the reference commit, allowing new annotations and a changed build timestamp. It also checks local destinations, basic heading anchors and retention of tables and figures. It cannot verify that every sentence supported by a working URL is true. The [literature notes](literature-evidence.md) cover specific substantive attributions. An accessible [copy of Network Dissection](https://arxiv.org/pdf/1704.05796#page=5) supplements the original protocol's publisher link.

The [GoalReachAnt model card](https://huggingface.co/BurnyCoder/GoalReachAnt/blob/70fa37e7162f2dd750f16b9b4c56c3673b9b6106/README.md) agrees with the [pilot](../../results/ant-sb3/pilot/summary.json), checkpoint metadata and [example](https://huggingface.co/BurnyCoder/GoalReachAnt/blob/70fa37e7162f2dd750f16b9b4c56c3673b9b6106/example.json). We checked the example against the [first recorded trial](../../results/ant-sb3/pilot/trips/0000.npz), verified the [manifest](https://huggingface.co/BurnyCoder/GoalReachAnt/blob/70fa37e7162f2dd750f16b9b4c56c3673b9b6106/SHA256SUMS) and kept the model release unchanged. The [dataset card](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) incorporates the corrected README through the [release script](../../scripts/release.py).

### Reproduction

Use the full checkout and restore the [actor archives](../../docs/activity-sampling.md). The following CPU checks read the existing records. The media step also needs FFmpeg. Use the [separate replay instructions](cpu-replay.md) for targeted model comparisons. The [browser checks](../../scripts/check_evidence_notes.py) require Playwright and Chrome.

```powershell
uv sync --frozen
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:HIP_VISIBLE_DEVICES = "-1"
$env:MUJOCO_GL = "disable"
uv run --frozen python -m scripts.recheck_readers
uv run --frozen python scripts/recheck_secondary.py
uv run --frozen python scripts/recheck_fields.py
uv run --frozen python scripts/recheck_holds.py
uv run --frozen python scripts/recheck_circuit.py
uv run --frozen python run.py report
uv run --frozen python scripts/recheck_media.py
uv run --frozen python scripts/check_cpu_publication.py
uv run --frozen python -m pytest -q
```

For browser verification, serve the local dashboard with `uv run --frozen python scripts/dashboard.py`. In another terminal run `uv run --no-project --with playwright python scripts/check_evidence_notes.py http://127.0.0.1:18436/`. The check compares the rendered warning with the input counts, switches policies and follows each changed example into the replay viewer.

## Verification plan

- Compare the archived commands with [targeted CPU replays](cpu-replay-design.md). Preserve disagreements and incomplete comparisons. Keep language generation and unfinished experiments paused.
- Check the reader inputs and labels, known-answer controls, held-out rule predictions and paired interventions against the original records. Test whether a displayed comparison can distinguish its two inputs. Keep the published scores even if a measurement limitation emerges.
- Reconstruct the sustained interventions from paired trials. Check the planned arm comparisons, decision thresholds, direction, time window and example selection. Retain the illustrations even when the lower index tie rule gives another example.
- Recompute the [MountainCar circuit criteria](../ars-circuit-protocol.md) on validation and reserved starts. Compare recorded control sequences with [Gym's equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py). Check errors on common inputs separately from trips under each controller's own actions. Require the registered selection, all gates and paired summary values to agree, allowing only numerical roundoff.
- Match report text, numerical tables, visual encodings and source links to the underlying data. Keep observations and interventions from a reset together. A [confidence interval](https://neurips.cc/public/guides/PaperChecklist) over fresh starts does not measure uncertainty across independently trained policies.
- Keep original runs and locked files intact. Check tracked asset retention, the rebuilt paper, the explorer and both public Hub cards. Record the limitations of coverage and any retraining required.
