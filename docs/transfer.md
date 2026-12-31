# Reproducing the transfer setup

**PointMass measurement limit.** [Amendment 02](../reports/amendment-02.md) changed the synthetic validation panel only. In the held-out comparison, rounding sometimes made distinct observations look identical to the reader. The [precision check](../reports/reviews/reader-evidence.md#what-the-pointmass-reader-could-see) counts those pairs and reports a separate descriptive analysis using only pairs with different printed numbers. The [original scores](../results/transfer/pointmass/language/summary.json) still include all pairs. A future test should verify distinguishability at the chosen precision before collecting answers and use fresh data.

Start in the project root. Install the pinned study dependencies with `uv sync --frozen` and set `MODEL_DIR` in the local `.env` file to the shared model cache. The [actor inventory](../reports/controller-sources.md) gives the saved releases and the [configuration](../configs/transfer.json) gives the content checksums. These commands do not call a trained controller.

```powershell
uv run --frozen python scripts/check_sources.py --download
uv run --frozen python scripts/transfer_setup.py
uv run --frozen pytest -q tests/test_legacy.py tests/test_sources.py
```

[Setup](../scripts/transfer_setup.py) imports the [Gym 0.21.0 source](https://pypi.org/project/gym/0.21.0/) directly. Files go under the ignored `artifacts/transfer` directory. Only a separate reference process prepends these paths to its Python imports. Keep the project's original versions of NumPy and PyTorch. The goal is to compare policy code on identical data. This does not recreate the original Python interpreter, PyTorch release or operating system.

| Controller | Reference implementation | Qualification boundary |
| --- | --- | --- |
| MountainCar ARS | [SB3 Contrib 1.5.1a8](https://pypi.org/project/sb3-contrib/1.5.1a8/) and [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/) | Check the bounded output against a separate affine computation. |
| MountainCar PPO | [SB3 1.5.1a6 source](https://github.com/DLR-RM/stable-baselines3/tree/0fadc94df3d658dbfac1b727d5b7febf336e4a36) | The archive stores a version, not a commit. Use the [version bump](https://github.com/DLR-RM/stable-baselines3/blob/0fadc94df3d658dbfac1b727d5b7febf336e4a36/stable_baselines3/version.txt). Do not assume bitwise equivalence to the publisher's machine. |
| PointMass DDPG | [SB3 1.7.0](https://pypi.org/project/stable-baselines3/1.7.0/) and [Control Suite](https://pypi.org/project/dm-control/1.0.14/) | The publisher does not pin the original wrapper. Verify observation and action ordering. Report the replay as a compatible task. |
| Swimmer and Hopper | [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/), [Gym assets](https://github.com/openai/gym/tree/v0.21.0/gym/envs/mujoco/assets) and [MuJoCo 2.3.3](https://pypi.org/project/mujoco/2.3.3/) | Read Swimmer directly. Convert Hopper through the [MuJoCo 2.1.0 compiler](https://github.com/google-deepmind/mujoco/releases/tag/2.1.0). Changes in numerical precision and simulator versions may affect later movement. |
| BipedalWalker | [SB3 1.5.1a8](https://pypi.org/project/stable-baselines3/1.5.1a8/), [Gym walker](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py) and [Box2D](https://pypi.org/project/Box2D/2.3.10/) | Check replay of the exact prefix in the same process, including both contacts and terrain. |

[Import reports](../results/sources/imports/) check optional packages, the task registry, and static simulator dimensions. These are preparation checks only. Results of the separate policy, movement and intervention tests belong to the [transfer protocol](../reports/transfer-protocol.md). The [primary Ant study](protocol.md) runs with a separate import path throughout.

## What happened to the foot

The [source XML](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/assets/hopper.xml#L27-L29) uses global coordinates and the string `0.13/2` in the foot’s frame. Current readers reject the [old frame convention](https://github.com/Farama-Foundation/Gymnasium/issues/597) or the string. The setup verifies the compiler archive against its published SHA-256, sends the original file to that utility and writes its local-coordinate export to a separate file. It leaves the Gym source untouched. The setup targets Windows and Linux x86-64. The local verification used Windows.

The [geometry test](../tests/test_legacy.py) checks the re-exported local frame and the world positions of the hinge and capsule at rest. The frame origin and capsule center are different points. The export can round numbers such as joint limits. Preserving these anchors does not establish that long trajectories will agree between different simulator versions.

## Simulator checks

Run `uv run --frozen pytest -q tests/test_transfer_tasks.py` after setup. The [test](../tests/test_transfer_tasks.py) uses a fixed random command sequence and repeats the whole trip and a suffix from the same state. It compares all components of each returned step, including the observations, recorded physical state, reward, goal and stop indicators. It tests a short prefix. Each later pilot also checks full episodes.

- Both cars use [Gym's continuous car](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py) and the [registered horizon](https://github.com/openai/gym/blob/v0.21.0/gym/envs/__init__.py). Use the simulator's goal signal before rounding the next position.
- PointMass uses [Control Suite easy](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py). Count entry into the [target sphere](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml), including initial hits. Continue until the official stop, recording the proportion of post-command positions inside the region. Crossing means a negative projection onto the initial displacement from the center. A crossing can miss the region. The [Euler driver](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/mujoco/engine.py) requires refreshing the first half step after restoration.
- The [Swimmer](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/swimmer_v4.py) and [Hopper](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/hopper_v4.py) drivers use the archived Gym assets and its reset generator. They preserve the old reward and observation equations. The [wrapper](../src/transfer/tasks.py) stores omitted positions, unbounded velocity, time and the solver warm start for replay. It appends the remaining interval to Swimmer's input as in [SB3 Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/common/wrappers/time_feature.py).
- The [walker](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py) initially failed replay despite the same seed. Recreating the physics world and replaying the entire prefix fixed the test. [Box2D's author](https://box2d.org/posts/2024/08/determinism/) explains how reusing a world can change the simulation order. The recorded leg coordinates are the lower-leg body centers.

## Tracing a controller

After the Ant neuron study, run each [phase](../reports/runs.md) separately, with publication and review between the intact pilot and controls. For example, the first invocation is

```powershell
uv run --frozen python scripts/measure.py transfer car-ars pilot
```

Use the keys `car-ars`, `car-ppo`, `pointmass`, `swimmer`, `hopper` and `walker` in order. The [reference](../src/transfer/reference.py) loads all saved policy tensors with strict shape and key checking. The [instrumented actor](../src/transfer/actor.py) applies the original hidden nonlinearities, clipping and squashing. Both use the same archived observation moments. The two normalization calculations check implementation agreement conditional on that extraction. They cannot detect an extraction mistake shared by both.

The [pilot](../src/transfer/rollout.py) compares normalized inputs, post-activation values, pre-bound commands and executed commands against the library. It checks every unchanged reinsertion and replays all actions. The [qualification gate](../src/transfer/trials.py) blocks controls if the pilot fails. The next stages are `controls`, `discovery` and `validation`. Only the later frozen study may open `test`. No phase schedules another automatically. Rerunning the same stage resumes from complete compressed trials. Estimated speed is net displacement divided by the duration of a trial, averaged equally across starts. Failures are retained.

After each trajectory stage run the [independent audit](../scripts/audit_transfer.py) with the controller and phase names, for example `uv run --frozen python scripts/audit_transfer.py car-ars pilot`. It reads the saved states and commands without running a policy. It compares all published sample rows and the per-episode outcomes, disallows overlap of reset seeds between independent splits and checks that the paired controls begin at their corresponding pilot states. For the two cars it also reconstructs each step with the [Gym equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121). The flag condition uses the position before rounding to float32. Replaying only the printed coordinates would lose this distinction.

## Mathematical explanations

The [motion display](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#transfer) uses the [stored first start](../src/publication/transfer_motion.py) and matches observations, positions and motor commands by the original decision number. Lines join sampled values. They include the terminal point, which has no following command. The hill profile uses the [Gym height function](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L116-L117) with compressed vertical scale. The displayed tree and symbolic fit predict raw activations. Qwen sees responses standardized with discovery statistics, so a negative number can denote below-average activity in a neuron whose raw response is never negative.

The [fit and score phases](../src/transfer/ruleset.py) reuse the [per-neuron tree fitter](../src/locomotion/rules.py), [symbolic search](../src/locomotion/secondary.py) and [independent interval calculation](../src/publication/primary_audit.py). After validation data are collected, `fit` fits native rules and checks recovery on the original sensor scale. It also checks a signed permutation and verifies that inverting a rotation preserves motor commands. The saved formulas include the validation errors and node counts along the candidate path.

After freezing the inputs and collecting independent trials, `score` compares the original rules against all registered rotations. As in Ant, the descriptive alternatives use the first four rotations. For each policy the depth-three comparison is primary. Secondary analyses repeat the comparison with depth-two and depth-four trees, linear regression, short formulas and the constant prediction. The [synthetic test](../tests/test_transfer_rules.py) uses layers of different widths and checks the constant placeholder. All widths, including action sizes, come from the [checked archives](../reports/controller-sources.md).

## Replaying a hidden response

Run `steer-discovery` after fitting the rules. Run `steer-test` only after freezing the inputs and collecting held-out trips. The [matching code](../src/transfer/matching.py) takes two eligible observations from one unmodified trip, using the [task-specific criteria](../reports/transfer-protocol.md#paired-interventions). Each direction counts half. For example, on the hill the car is near the same position, once moving left and once moving right. During the intervention it keeps its physical state and receives a single hidden value from the other visit.

The [runner](../src/transfer/interventions.py) verifies the source trip and saves an archive per scheduled start, including missing pairs. Each archive with a match contains the observed states, chosen times, layer and unit indices, perturbation seeds, commands before and after bounding, and the [physical trajectories](../src/transfer/edits.py). An unmodified continuation has to reproduce the original suffix. A whole-layer transfer has to reproduce the other state's command. A random direction has the same requested length as the scalar change. A repeated command from the same reset can reuse its deterministic continuation. Sustained edits and unchanged reinsertion checks always run separately.

The [analysis](../src/transfer/outcomes.py) compares commands along the line between the two policy outputs. The projection is zero by convention when those commands are identical. It separately measures movement after five decisions and full-trip outcomes for discovery-selected units and controls. The matched peers use the same discovery ranks throughout. Intervals use complete starts. A directional command effect need not improve performance or identify a unique cause of movement. [Analytical tests](../tests/test_transfer_edits.py) include a known winner, a missing match, an archive resume and a change of signature.

## Local descriptions and reading

After both intervention phases, run `uv run --frozen python scripts/audit_transfer_edits.py car-ars` with the corresponding key. The [independent audit](../src/publication/transfer_effect_audit.py) recomputes the original and donor command comparison, distances, scalar selection, peer ranks, selected paired contrasts and duration, arrival, speed and fall comparisons using the recorded interventions. It checks the stored motor values and sampled outcomes without re-running the simulation.

Use the [local server and model settings](../README.md) for Ant with `ANT_BACKEND=ollama`, `LLAMA_BATCH=8` and the loopback `LLAMA_URL` in the project’s private `.env`. These phases use the [registered protocol](../reports/transfer-protocol.md#numerical-and-language-comparisons) and the [same decoding and request cache](../src/locomotion/language.py) as Ant. All phases accept one controller key. Launch each separately using `uv run --frozen python scripts/measure.py transfer car-ars PHASE`, replacing `PHASE` with the phase name.

1. Run `llm-write` after `fit`. Qwen receives labeled discovery observations only. The [glossary and examples](../src/transfer/prompts.py) use each body's actual input columns. A constant unit keeps its place in each comparison.
2. Run `llm-calibrate`. Gemma receives synthetic validation comparisons in the three registered conditions. The two car fields each supply twice as many examples as an individual field on another body. Calibration always precedes the held-out comparison.
3. After `steer-discovery` and both language phases, run `freeze`. The [manifest](../src/transfer/lock.py) binds the release, trials, interventions, code, seed assignments, prompts and replies. Archive it before opening `test`.
4. Run `test` before `score`, `steer-test` and `llm-judge`. The [reader](../src/transfer/text.py) gets the same distinct held-out trips for all units in a policy. The first unit within each layer and basis also gets the reversed description.
5. Run `llm-score` once the reader finishes. [Offline scoring](../src/transfer/text_scores.py) verifies the prompts, decoded answers, sampled rows and truth labels, then computes matched and shuffled scores. [An automated test](../tests/test_transfer_rules.py) deliberately changes an answer and requires a failure. A failed calibration leaves this policy's language result inconclusive.

## Full trajectories

The small analysis samples, per-episode summaries, paired interventions, original pilots and language archives stay with the source. Git also contains every original MountainCar trip. For the other transfer controllers the full-resolution actor traces for discovery, validation and test are distributed as [GitHub release assets](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) and in the same [Hub dataset](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) as the study. This keeps the code clone smaller and follows [GitHub Pages size guidance](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

Each published phase has an `archive.json` in its results folder. The manifest contains the bundle digest, byte length, both download addresses and trial count. The phase's `summary.json` gives the digest for every original compressed trajectory. Use the [restoration command](../scripts/traces.py) before replaying a published lock or intervention. For example, after all PointMass phases have been published, run

```powershell
uv run --frozen python scripts/traces.py fetch pointmass discovery validation test
```

Select only the phases that have a receipt. The other keys are `swimmer`, `hopper` and `walker`. The [checks](../src/publication/traces.py) verify every file and preserve any conflicting local changes. Restoring the raw files is unnecessary for rendering the report. Study maintainers run the same command with `publish` instead of `fetch` to create the two archives and a receipt. The command uploads only the declared actor files.

## Sustained MountainCar comparison

The [protocol](../reports/car-hold-protocol.md) explains how the first random direction, held neuron and unedited branches are selected. For a fresh measurement, complete the ARS matched test in a separate working copy, with no existing `results/car-hold` output. Save the original records in the published copy. Reproduce the early actions and endpoints before adding the matched controls.

```powershell
uv run --frozen python scripts/measure.py car-hold replay --jobs 4
uv run --frozen python scripts/measure.py car-hold controls --jobs 4
```

For a render from the published results, start here with FFmpeg on the path. The [renderer](../src/publication/car_film.py) projects real positions onto the [Gym hill](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L123-L142). The [checks](../src/publication/car_control.py) recompute the dynamics for each recorded trajectory and the interval for each paired delay. The movie includes the first random direction. The [interactive graph](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#car-movie) uses all control draws.

```powershell
uv run --frozen python scripts/car_film.py
uv run --frozen python run.py report
```

## What the resource percentages mean

[Whole-machine sampling](../scripts/measure.py) runs throughout each command. A separate [Windows sample](../scripts/measure_engines.ps1) can measure the dedicated GPU model runner in isolation. For one interval, pass the current runner process ID, the controller key and a named group of the three active processes. For example, with `$server`, `$runner` and `$client` set to those integer IDs, use

```powershell
.\scripts\measure_engines.ps1 -Controller car-ars -RunnerId $runner -Workers @{write=@($server,$runner,$client)} -Seconds 30
```

Only the GPU commands issued by this runner enter the [busiest engine](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/) calculation. Use the cumulative [running times](https://learn.microsoft.com/en-us/windows/win32/wmisdk/timer-algorithm-counter-types) at the ends of the window. An out-of-range difference suppresses utilization. Video occupancy is the average dedicated allocation divided by total device memory. CPU measures process-seconds divided by elapsed time and logical processor count. Resident memory adds the three working sets at the end of the window, including any shared pages. A process exit or identity change invalidates the run. A single interval may miss initialization or peaks.

## PointMass validation correction

Use `uv run --frozen python scripts/measure.py transfer pointmass PHASE` for all stages, including offline verification. This invokes [the PointMass-specific runner](../scripts/pointmass_transfer.py). Full-distribution validation inputs led to indistinguishable signed pairs at the displayed precision. [Amendment 02](../reports/amendment-02.md) specifies how we handled this before receiving any reader output. The original controller, observations, discovery writing, held-out observations and scoring did not change. The original generator's failure, printed quantiles and the validation sample digest are stored in the [design record](../results/transfer/pointmass/validation/calibration-design.json). The original entry point still verifies earlier policies unchanged.

## Forward-motion audits

For each Swimmer and Hopper stage, run `uv run --frozen python scripts/audit_transfer.py swimmer pilot` with the appropriate policy and phase names. The [independent checks](../reports/reviews/24-forward-motion.md) compare every reward and observation against recorded physical states, including the final observation, time feature for Swimmer and termination for Hopper. The [Gym assets](https://github.com/openai/gym/tree/v0.21.0/gym/envs/mujoco/assets) specify the substep durations. Each decision advances four substeps. The [tests](../tests/test_forward_audit.py) include a reward swap that a sum-only check would miss. For complete reader panels use `uv run --frozen python scripts/audit_transfer_reader.py swimmer` after offline scoring. It verifies all labels, per-target accuracies and layer-specific null permutations.
