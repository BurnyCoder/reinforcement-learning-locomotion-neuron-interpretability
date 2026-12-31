# Planned runs and implementation sequence

The [current replay design](reviews/cpu-replay-design.md) fixes the tested cases. The [observed comparisons](reviews/cpu-replay.md) use existing checkpoints and archived starts. They add no new training seeds or scientific test panels.

**Independent CPU checks.** The [review](reviews/independent-review.md) and [controller replay table](reviews/independent-controller-table.md) separate checked records from new experiments. These checks used archived descriptions and reader answers and left training, language inference and reserved tests untouched.

The [whole-trip Hopper follow-up](hopper-hold-protocol.md) uses the existing PPO actor and independent resets. It changes the intervention onset and matches the control durations. The [test of the missed opening response](reviews/34-hopper-holds.md) contrasts full suppression with sampling-time suppression. The [replay commands](../docs/hopper-holds.md) include CPU and system resource logging. There is no model training or paid inference.

See the [current progress ledger](progress.md) for phase counts, measured hardware percentages and timing. This is the prospective run matrix. All forecast counts are derived from layer widths and design constants, subject to runtime verification.

**Run record.** [Reference replays](../results/reference/), [corrected natural pilot](../results/ant-sb3/pilot/summary.json), [paired pilot](../results/ant-sb3/steering/pilot/summary.json) and [held-out competence comparison](../results/ant-sb3/test/summary.json) are complete. The [review](reviews/09-goal-use.md) covers the positive goal-use result and the misleading ordering by cumulative reward. [Generated estimates](summary.md) include timings and current coverage. The [previous discovery and local inference records](../results/ant/) were retired under [amendment 01](amendment-01.md). There is no hosted inference bill. For each later agent see [live study coverage](progress.md#study-coverage) and the [transfer results](summary.md#transfer-to-other-policies).

The corrected [discovery](../results/ant-sb3/discovery/summary.json), [validation](../results/ant-sb3/validation/summary.json), [fitted rules](../results/ant-sb3/rules/) and [candidate screen](../results/ant-sb3/steering/discovery/summary.json) have finished. The [live monitor](http://127.0.0.1:18436/) shows current local language progress. The published figures are snapshots.

## Run order

### First circuit comparison

The [one-layer ARS protocol](ars-circuit-protocol.md) begins after all neuron studies. Use the same trained MountainCar and the [pinned releases](transfer-protocol.md). No new reward training, hosted model calls or language-model grading. CPU evaluation preserves the verified single-observation arithmetic. Worker and system measurements go in the circuit result directory.

| Phase | Inputs | What changes | Outcome |
|---|---|---|---|
| Paths | Discovery and validation trips | One input edge, a hidden response or a pair of responses | Contributions before and after the motor bound, sham checks and matched controls |
| Fitting | Discovery observations and original responses | Mean, affine, tree and short symbolic rules | Validation error and complexity per response |
| Selection | Full validation starts | Replace successively more hidden functions or reconstruct with a new readout | Every size, rejection reasons and a frozen choice |
| Assessment | Reserved circuit starts | Selected version, descriptive alternatives, random, constant and direct controls | Action error, closed-loop performance, donor swap, suppression delay and sensitivity to initial velocity |

The [review](reviews/37-ars-circuit.md) records limits of interpreting the result. Test connected layers in the PPO car next.

### Additional studies

The [foot and target comparison](foot-goal-protocol.md) adds one independent supplementary run on the frozen Ant. Use the existing CPU reference actor for exact single-observation replay. Cross two warm-ups, two current directions and all intervention arms within each fresh reset. No RL training or additional language inference is involved.

**PointMass addition.** After qualifying the agent and collecting its natural discovery data, use the [separate deflection protocol](point-hold-protocol.md). Verify identity on the simulator, screen all units at their observed maxima, fix two directions, then check those directions and both sets of controls on new resets. The geometry test has its own seeds and does not change the transfer comparison or the order of the later policies.

**Additional priority after MountainCar ARS.** The [sustained Ant protocol](ant-clamp-protocol.md) adds an all-neuron clamp screen, independent confirmation with matched units and directions, varied goal headings, and synchronized films from archived motion. The existing five-step transfer and all original neuron and circuit studies retain their own seeds, estimands and status.

The [Ant language evaluation](summary.md#h2--blind-description-test) finished, including the rotated panel, deliberate reversals and sparse comparisons. The [independent audit](../results/ant-sb3/audit/blind.json) checked the observed answers and intervals. The [reader review](reviews/15-ant-language.md) explains the inconclusive result. The [transfer implementation review](reviews/14-transfer-implementation.md) identifies checks required before interpreting each new controller.

The [Ant steering test](summary.md#h3--paired-intervention-test) finished. The [independent review](reviews/13-steering.md) confirmed the candidate set, paired measurements and decision thresholds. The original, swapped, random and clamped trajectories are available in the [raw records](../results/ant-sb3/steering/test/). The earlier discovery screen selected the candidates. The new starts measured their effects. No candidate met all criteria.

The [primary Ant rule comparison](summary.md#h1--individual-neurons-versus-rotations) has completed. Its [review](reviews/11-neuron-prediction.md) separates the registered effect, individual layer estimates and exploratory influence checks. The [sensitivity runs](summary.md#secondary-rule-comparisons) also finished. They vary tree depth, coordinates and access to the goal, compare symbolic and linear rules, and evaluate random rectified features. [Independent verification](reviews/12-sensitivity.md) covers the positive, null and negative comparisons.

The [Qwen writer](../results/ant-sb3/language/write/model.json) has completed the full Ant [description inventory](../results/ant-sb3/language/frozen.json). The [final prompt audit](../results/ant-sb3/audit/writer-complete.json) reproduced the inputs and verified the saved texts. The current backend is a dedicated local Ollama server with the pinned GGUF weights, following the [inference retry](experiments/ant/learnings.md). The measured [progress ledger](progress.md) supersedes the workload examples below for phases that have run.

The [transfer archive inventory](controller-sources.md) confirms the actor widths below using the published tensors. It records saved timesteps and upstream evaluations under their [pinned revisions](../configs/transfer.json). [Simulator prefix replay](../docs/transfer.md#simulator-checks) passed for each configuration using fixed commands. Trained transfer policy qualification and inference follow the Ant neuron study.

| Order and actor | Hidden layer widths | Task | Main intervention question |
| --- | --- | --- | --- |
| 1 · [GoalReachAnt](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip) | 256 + 256 + 256 + 256 | Walk to a variable destination | Does swapping one response to a different target change early displacement? |
| 2 · [MountainCarContinuous, ARS](https://huggingface.co/sb3/ars-MountainCarContinuous-v0) | 16 | Reach a fixed hilltop | Does a neuron influence push direction and the momentum gained on descent? |
| 3 · [MountainCarContinuous, PPO](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0) | 64 + 64 | Same task, deeper network | Which second-layer neurons carry that effect? |
| 4 · [PointMass, DDPG](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0) | 300 + 200 | Reach a fixed point in two dimensions | Does a change affect braking near the target? |
| 5 · [Swimmer, PPO](https://huggingface.co/sb3/ppo-Swimmer-v3) | 64 + 64 | Swim forward | Does changing a unit alter the relative timing of the two joints? |
| 6 · [Hopper, PPO](https://huggingface.co/sb3/ppo-Hopper-v3) | 256 + 256 | Hop forward | Does the intervention affect take-off, landing or balance? |
| 7 · [BipedalWalker, PPO](https://huggingface.co/sb3/ppo-BipedalWalker-v3) | 64 + 64 | Reach a fixed finish line | Does a change alter foot placement, falls or completion? |

ARS stands for Augmented Random Search, which adjusts weights using returns. PPO stands for Proximal Policy Optimization. DDPG stands for Deep Deterministic Policy Gradient. Ant uses Soft Actor-Critic. These identify how the published networks were trained. All subsequent study runs use fixed weights.

**Coverage.** Check actual hidden sizes, activation functions, training origin, available licenses, simulator versions and wrapper order against archived files. Retain the original networks as the reference. Reproduce preprocessing with saved observation statistics and time features. Never substitute a current simulator version silently. If native replay fails, record the mismatch and test an isolated compatible environment before replacing a checkpoint.

**Ant first.** Complete all neuron tests for Ant, including controls and an initial results review, before moving to MountainCar. Within each later network qualify the policy first, collect original behavior, then run matched interventions and controls. Keep the primary analysis exclusive to Ant. Other agents test transfer and are reported separately.

**Reader calibration failed.** The [validation run](../results/ant-sb3/language/calibrate/calibration.json) used eight pairs per prompt. The [audit](../results/ant-sb3/audit/calibration.json) reproduced the answer key and scores. The original held-out reading procedure and the decision rule remain fixed. A [supplementary single-pair diagnostic](experiments/ant/reader-diagnostic.md) is a separate exploratory check of format dependence.

<!-- run-record -->
| Controller | Stage | Neurons | Qwen | Gemma | Tree gap | Language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GoalReachAnt](experiments/ant/experiment.md) | Neuron study complete | 1,024 | 2,048 | 2,048 | +0.0599 | inconclusive |
| [MountainCar ARS](experiments/car-ars/experiment.md) | Neuron study complete | 16 | 32 | 32 | +0.0628 | inconclusive |
| [MountainCar PPO](experiments/car-ppo/experiment.md) | Neuron study complete | 128 | 256 | 256 | -0.0079 | inconclusive |
| [PointMass](experiments/pointmass/experiment.md) | Neuron study complete | 500 | 1,000 | 1,000 | +0.0038 | inconclusive |
| [Swimmer](experiments/swimmer/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0129 | inconclusive |
| [Hopper](experiments/hopper/experiment.md) | Neuron study complete | 512 | 1,024 | 1,024 | +0.0792 | inconclusive |
| [BipedalWalker](experiments/walker/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0567 | inconclusive |

Qwen counts saved descriptions and Gemma counts completed question panels, including the rotated controls and failed attempts. The tree gap is test prediction skill for neurons minus skill for rotations. A dash means no estimate. An inconclusive language result can follow from reader calibration alone. Completing a test does not imply support for its hypothesis.

![Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.](../docs/policies.svg)

Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.

How predictable was the activity? Tree and Linear predict ordinary neuron outputs on held-out trips. Mixed gives the same tree method random mixtures of each layer. Zero skill matches guessing the discovery mean. A score of one means zero squared error. The last three columns test Gemma separately on validation pairs with an exact rule, its reversal or no description.

| Controller | Tree | Mixed | Linear | Exact | Reversed | Absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ant | 0.1759 | 0.1160 | 0.2496 | 49.2% | 50.8% | 53.1% |
| Car · ARS | 0.8378 | 0.7750 | 0.6349 | 51.6% | 46.1% | 50.8% |
| Car · PPO | 0.8435 | 0.8514 | 0.8896 | 52.3% | 47.7% | 53.9% |
| PointMass | 0.7218 | 0.7180 | 0.6400 | 60.9% | 49.2% | 51.6% |
| Swimmer | 0.9485 | 0.9356 | 0.9539 | 63.3% | 57.0% | 62.5% |
| Hopper | 0.8747 | 0.7955 | 0.8268 | 49.2% | 44.5% | 50.8% |
| BipedalWalker | 0.6929 | 0.6362 | 0.8057 | 52.3% | 50.8% | 53.1% |

The paired interval favored individual neurons for 5 of 7 controllers (Ant, Car · ARS, Swimmer, Hopper, BipedalWalker), favored mixtures for Car · PPO and included zero for PointMass. The lower endpoint exceeded the proposed 0.02 margin for Ant, Car · ARS, Hopper, BipedalWalker. These are separate comparisons on fixed checkpoints. They share tasks and cannot estimate prevalence across trained policies.

Ant illustrates why the two questions differ. Its native tree score of 0.1759 exceeds the mixed score of 0.1160, yet the native linear rule scores 0.2496. This last comparison is descriptive. Gemma failed the calibration requirements for 7 of 7 controllers. A failed reader leaves the quality of the explanations unresolved.

### Can three rules drive the car?

On fresh starts the frozen replacement fit-03 passed the planned test. It uses rules for units 4, 8 and 11. It stores 26 numerical values compared with 65 in the original network. It reached the flag on 256 of 256 starts, compared with 256 for the original. The average difference in commands was 2.91% of the full motor range. Silencing unit 8 added an average of 284.7 decisions until arrival or the time limit in the replacement and 35.0 in the original. Under suppression, the replacement timed out on 8 of 510 visits and the original on 0 of 510. The test required the same direction of change. The magnitude differed substantially. [All versions, controls and interventions](experiments/ars-circuit/experiment.md)

![Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.](../docs/ars-circuit.svg)

Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.

**Did we miss any activity?** 99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value. [All checked policies and recording counts](experiments/activity-sampling/experiment.md)

**A burst that the sampling missed.** Hopper neuron L1 U172 had a positive response on every one of 640 recorded discovery, validation and test trips. Across all trips, positive responses occurred only within the range of decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero. [See the prompt](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields).

![Hopper activity by decision. Orange lines mark the observations kept for the rules.](../docs/hopper-activity.svg)

**Which observations did Qwen pick?** On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero. Here a simple predictor learns the sign from recorded trips. This leaves the original language result unchanged. [Estimates and limitations](experiments/rule-fields/experiment.md) · [Inspect each rule and its fields](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#rule-fields)
<!-- end-run-record -->

## Milestones and checks

### 1 · Freeze the research design

Before model inference, confirm the prior-art search against papers, source code and model cards. Document standard methods, novelty, known limitations, the exact policy roster, splits, seed streams, interventions, metrics, thresholds, failure rules and run budgets. Label choices made after seeing outcomes. Archive the plan, reviews and preregistration with a detailed README on GitHub before results exist.

Use the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) to check reporting. Keep a separate review of possible leakage, misleading controls, multiple testing and publication claims. Distinguish the published source checkpoints from project results.

### 2 · Build replay and instrumentation

Use a local uv environment and a small wrapper that calls independent simulator adapters, activation recording, intervention replay, scoring and report generation. Pin compatible dependencies per simulator where needed. Write tests before each component. Publish the code and tests before the first model run, with an initially empty results dashboard and the planned paper and data documentation.

**Data flow.** The simulator provides observations and a restorable state. The frozen actor produces layer values and a motor command. The simulator applies the command. An immutable episode record joins these by checkpoint, reset, branch and decision. The explanation code reads discovery records. The scoring code joins frozen predictions to separate test records. Reports and visualizations read only those scored records.

**Verification.** Test input order, action scaling, exact replay, no-op hooks, full-layer donor swaps, inverse rotations, seed separation, first-hit logging and recovery after a forced interruption. Prove that rerendering reports triggers no model calls. Publish the project materials to GitHub and Hugging Face before the first long evaluation. Use one collection of project artifacts and links to original weights where redistribution rights are unclear.

### 3 · Pilot Ant and the local language models

Run the 32 engineering starts. Replay unmodified Ant first. Check deterministic equivalence, first arrival and goal sensitivity. Prioritize local Qwen 3.5 for the first language pilot and all explanation generation. Save its complete outputs before loading local Gemma 4 for the separate blinded test. Use synthetic signals and Ant observations for calibration. Freeze model digests, prompt format and batch size before the locked test.

Keep a dashboard of completed and remaining starts, neurons, control arms and language requests. Track elapsed time, memory, GPU use, CPU use, valid response rate and failure causes. Stream full prompts, replies, software versions and timestamps to local logs. Keep hidden test outcomes inaccessible during explanation selection.

### 4 · Finish individual neuron studies

The [transfer protocol](transfer-protocol.md) states the natural observation matches, exact action comparison and descriptive tests for the six later networks. The [pre-evaluation review](reviews/10-transfer-design.md) explains why a command change cannot substitute for an arrival result.

Run discovery, validation, the locked comparison and paired steering tests for Ant. Save all units, successful or otherwise. Recompute summary scores directly from raw records, review discrepancies and publish that checkpoint’s results before beginning the next one.

Transfer the same explanation limits, paired design and evaluation categories to the remaining actors. Adapt the intervention to a feature the agent actually sees. Use a distinct held-out test for each network. If paired states lack support, report insufficient coverage and keep deliberate out-of-distribution probes separate.

- **MountainCar.** Pair visits to similar [positions at different velocities](https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/). Test force, later height and hilltop success. Check the [one-layer computation](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/ars/policies.py#L20-L47) exactly. Log both raw and bounded output. Treat the second network as a comparison across architectures and training methods.

- **PointMass.** Match distances while varying radial velocity. Measure braking, overshoot, time inside the [target region](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/point_mass.py#L100-L115) and first entry. The destination is fixed.

- **Swimmer and Hopper.** Match similar body positions with different joint speeds or contact phases. Preserve [Swimmer’s time feature](https://huggingface.co/sb3/ppo-Swimmer-v3). Report [propulsion](https://gymnasium.farama.org/environments/mujoco/swimmer/), [height and forward speed](https://gymnasium.farama.org/environments/mujoco/hopper/), and failures. Avoid inferring navigation from forward speed.

- **BipedalWalker.** Pair comparable gait states with different foot contact. Record motor commands, contact timing, falls and [finish-line crossings](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py#L414-L457). Prefer deterministic replay of the full action prefix if the physics engine cannot restore all contact state. Reject any unmatched replay.

The [Ant recovery analysis](experiments/ant/recovery.md) specifies how we verify control identities and separate immediate command changes from later movement, orientation and arrival. It supplements the registered steering test.

### 5 · Reconstruct and challenge the circuits

After all neuron studies, begin with the 16-unit MountainCar. Test circuits in the deeper MountainCar and progressively more complex systems. Return to Ant for the broadest reconstruction. Compare intervention fidelity and behavior in normal and perturbed settings. Keep all failed replacements and all comparison curves.

Repeat the mathematical analysis with several random rotation banks and analysis seeds. For independent policy checks, consider the [second tiny MountainCar](https://huggingface.co/qgallouedec/ars-MountainCarContinuous-v0-522674030) only after the core roster, verifying distinct weights and documenting differences in training. It is an optional additional checkpoint, outside all counts here. No new training seeds are implied.

## Workload and recovery

**Estimated from layer widths.** There are 1,024 Ant neurons and 2,436 in the seven networks combined. The primary numerical comparison uses 32 rotations. The language study uses one fixed full rotation per layer to control runtime. That gives 2,048 Ant targets and 4,872 targets overall, counting original and control coordinates.

**Local inference.** With one full set of rotated controls, Ant needs 2,048 Qwen 3.5 explanations. Eight test pairs per batch would require 8,192 Gemma 4 evaluation calls for Ant. The seven policies together would need 4,872 Qwen calls and 19,488 Gemma calls before extra controls, sparse panels or retries. Run one model at a time using [llama.cpp in text mode](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#general) without the separate image or audio projector. Measure peak memory and check the longest prompts. If necessary, reduce batch size without truncating observations, then use partial CPU execution. Retain every neuron and both model families.

**Illustrative time only.** At a blended 2 seconds per call the nominal core language pass would take 13.5 hours. At 10 seconds it would take 67.7 hours. These are arithmetic scenarios, not measurements. Update estimates using the pilot’s input and output lengths, tokens per second, failures and measured simulator throughput. Local execution incurs no hosted API charge. Electricity is unpriced.

**Simulation.** The five-step Ant screen alone uses up to 1,310,720 simulator decisions before adding random changes, discovery, validation, original trajectories or longer trials. Reuse shared original runs and matched peer results. Batch neural computations on the GPU when faster, and keep simulator workers within available CPU and memory. Never claim a speedup without measuring it.

**Resume safely.** Store completed units and branches by run ID, checkpoint digest, input hash, prompt, model version, seed and requested intervention. Write atomically. Retry transient errors without silently duplicating or dropping failed records. Check resource use and progress during long runs. Pause and re-estimate if the measured schedule conflicts with the time budget. Preserve the full coverage requirement.

## Research release and independent review

Maintain the run matrix, progress, raw results, experiment history and lessons. Regenerate tables, confidence intervals, example replays and diagrams from those results with one command. Use the same frozen source across the README, docs, paper, interactive GitHub Pages explorer and Hugging Face cards. Publish the preregistration, code and checkpoint-specific findings at the required milestones.

Use the requested author details and disclosure in the paper. Keep source links and original licensing terms. Mark uncertainty, missing tests and negative results. Verify the public release against the archived outputs, including animations, mobile layouts, videos, figures and accessible text. Never publish credentials or unrelated local data.

**Done when** every eligible checkpoint and neuron is accounted for, every missing or failed test is visible, each causal claim has matched control evidence, the simplest and larger reconstructions have been attempted, and an independent reviewer can reproduce the headline comparisons from the archived data. A negative result satisfies the research goal when the test was valid.

The [additional Ant comparison](ant-posture-protocol.md) has its own identity checks, whole-network screen, frozen replication and exploratory all-bearing assessment. It adds kinematic outcomes and deliberately extrapolated levels. The original controller and the first comparison remain unchanged.
