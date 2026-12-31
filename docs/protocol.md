# Reproducing the Ant study

For a check of the released results, start with the [independent CPU verification guide](independent-checks.md). The full procedure below also describes collecting the original experiments.

Run the following from the repository root in order. The full primary protocol is in [reports/preregistration.md](../reports/preregistration.md). The published study uses a compatible [Gymnasium 0.29.1](https://pypi.org/project/gymnasium/0.29.1/) Ant-v4 and [MuJoCo 2.3.7](https://pypi.org/project/mujoco/2.3.7/) with Python 3.11. The source archive used Gymnasium 0.29.0 and did not record its exact physics patch. Log mismatches. Model weights stay fixed.

## Environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Use `uv sync --frozen` and `uv run --frozen pytest -q`. Optional settings belong in a local `.env` using [.env.example](../.env.example). The checkpoint is downloaded from [Farama's pinned source](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip) and both the archive and weight digests are checked before reading parameters.

Run `uv run --frozen python scripts/dashboard.py` in a separate terminal for local progress at http://127.0.0.1:18436/. Use `ANT_DASHBOARD_PORT` to choose another port. The dashboard reads status and the latest offline report. Prompts and outputs remain in timestamped local logs. The original `uv run python run.py dashboard` keeps the live counters on Ant. The [extended version](../scripts/dashboard.py) also tracks the latest transfer policy and shows finished simulator outcomes as they become available. Neither version exposes unfinished held-out accuracy.

## Engineering pilot only

The [source comparison](reference.md) tests the archived actor and simulator against Farama before exploration. [Amendment 01](../reports/amendment-01.md) explains why all new phases use `results/ant-sb3`. Use `uv run python scripts/audit_trips.py` to recheck original goals, reward sums and first-hit labels on the regenerated trips.

```powershell
uv run python run.py pilot
uv run python run.py steer-pilot
uv run python run.py report --movie
```

The first command runs all original trials before random and goal controls. It writes one compressed state and activation trace per original start and paired control records. Each file becomes visible only after a complete write. Resume with the same command. An optional `--limit 2` uses the first two starts only. The second command checks the one-step intervention on a small predefined subset, including full-layer and identity controls. These are engineering checks. Do not select neurons or thresholds from their apparent outcomes.

## Local text models

Install a [CUDA-enabled llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) and [hf](https://huggingface.co/docs/huggingface_hub/guides/cli). Obtain the language weights from the published repositories. No image projector is needed. Point `MODEL_DIR` to the same shared location and use a local server only. Model files, revision and prompt digests belong in the experimental record.

```powershell
hf download unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-Q4_K_M.gguf --local-dir artifacts/models
hf download google/gemma-4-E2B-it-qat-q4_0-gguf gemma-4-E2B_q4_0-it.gguf --revision 675cff42a74c774d6cb76f76d8eacb49b48c9b93 --local-dir artifacts/models
llama-server -m artifacts/models/Qwen3.5-4B-Q4_K_M.gguf -ngl auto -c 8192 -np 1 --host 127.0.0.1 --port 8080
```

Use a second terminal for `uv run python run.py llm-pilot`. After completing validation below, switch to the Gemma file for `uv run python run.py llm-calibrate`. Test the longest prompts before committing a batch size and use the same setting during scoring. If memory is tight, offload fewer layers to the GPU. Keep the two models separate. The [local server contract](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) includes structured output. A failed calibration makes the text result inconclusive.

## Discovery and held-out comparisons

For the [local Ollama runner](https://docs.ollama.com/import), this study initially used the default prompt cache. After the first saved batch we set `$env:LLAMA_ARG_CACHE_RAM='512'` in the server terminal before `ollama serve`. The [llama.cpp server cache size](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) is in MiB. Check the actual server logs for the effective limit. The setting does not reduce the per-request context. All completed records are reused after checking model, input and prompt fingerprints.

The Windows [Ollama import](https://docs.ollama.com/import) is an alternative local runner for the same two GGUF files. In a separate PowerShell terminal set `$env:OLLAMA_HOST='127.0.0.1:18435'`, `$env:OLLAMA_NO_CLOUD='1'`, `$env:OLLAMA_MAX_LOADED_MODELS='1'` and `$env:OLLAMA_MODELS` to an empty dedicated folder. Run `ollama serve`. Use the same host variable in the client terminal. Create two single-line Modelfiles, each containing `FROM` followed by the absolute path to the respective GGUF. Run `ollama create ant-qwen -f qwen.Modelfile` and `ollama create ant-gemma -f gemma.Modelfile`. Set `ANT_BACKEND=ollama` and `LLAMA_URL=http://127.0.0.1:18435` in the project .env. The same study commands will now use [local structured chat](https://docs.ollama.com/api/chat) with one model at a time. Both weights are verified on import use. Select the backend before discovery descriptions and keep it throughout.

```powershell
uv run python run.py discovery
uv run python run.py validation
uv run python run.py fit
uv run python run.py steer-discovery
# Run the local Qwen server for writing, then unload it.
uv run python run.py llm-write
# Launch the Gemma reader only after completing the Qwen writer.
uv run python scripts/measure.py llm-calibrate
uv run --frozen python scripts/audit_reader.py
uv run python run.py freeze
```

Commit and merge the complete discovery inputs and `results/ant-sb3/freeze.json` before collecting any held-out result. From the merged revision run `uv run --frozen python scripts/verify_snapshot.py`. This [check](../scripts/verify_snapshot.py) extracts only committed discovery inputs and code with [git archive](https://git-scm.com/docs/git-archive), checks every file digest and replays the original freeze verification in an isolated Python subprocess. It cannot generate a new manifest or read test outputs. The printed revision and manifest digest identify the verified snapshot. Keep the receipt with the run record.

Archive the resulting manifest, fitted rules, prompts, model IDs and candidate list before opening the locked data. Keep the same source, weights and generated records across restarts. A manifest mismatch needs an explicit amendment. For a fresh replication use a new checkout.

The [lock check](../src/locomotion/freeze.py) verifies the two sample digests, all language descriptions and their ordering, the reader used in calibration, and the code and prompt fingerprints. During initial locking it normalizes Windows line endings in the pinned JSON records to the repository's LF format. No numerical values change. Existing locks are only verified. See the [pre-test review](../reports/reviews/06-portability.md) for what the checks cover.

Validate the writer inputs offline with `uv run --frozen python scripts/audit_discovery.py`. Use `--limit 640` to reproduce the first independent prompt audit. To estimate reader text length, download the [pinned Gemma tokenizer](https://huggingface.co/google/gemma-4-E2B-it/blob/4adf15748de9e1a0097b6274cee9c15836c41c37/tokenizer.json) and run the following optional check.

```powershell
hf download google/gemma-4-E2B-it tokenizer.json --revision 4adf15748de9e1a0097b6274cee9c15836c41c37 --local-dir artifacts/gemma-tokenizer
uv run --frozen --with tokenizers==0.22.2 python scripts/audit_discovery.py --tokenizer artifacts/gemma-tokenizer/tokenizer.json
```

The [audit](../src/publication/audit.py) recomputes discovery coordinates, example rows, ordered prompts and the raw activation bands. Its length probe uses the longest validation observation and the longest audited answer in a reversed-description prompt. The probe excludes the chat template, and the [GGUF tokenizer](https://github.com/ggml-org/llama.cpp/blob/master/conversion/gemma.py) can differ. The serving logs remain the reference for actual context use.

```powershell
uv run python run.py test
uv run python run.py score
uv run python run.py steer-test
uv run python run.py secondary
# Start the same local Gemma server used for calibration.
uv run python run.py llm-judge
uv run python run.py llm-score
uv run --frozen python scripts/audit_blind.py
uv run python run.py report
```

The primary comparison uses 32 rotation banks. Secondary sensitivity checks use the first four, plus matching untrained random features. Secondary symbolic regression uses a bounded search over physical terms. The methods and their limitations are documented in the source and [run matrix](../reports/runs.md). The rendering command is offline. The rest of the controller roster and replacement experiments are later stages.

The [held-out report](../src/publication/heldout.py) recomputes per-neuron prediction skill from each archived tree. Each trip receives equal weight. The denominator for a neuron is its test error when predicting the discovery mean. Zero energy is undefined. The primary layer score pools errors and energies before dividing. An arithmetic average of the individual scores would generally give a different result. For displacement, first average all random draws for a given neuron and direction, then both directions and then independent starts. Only the frozen candidate set can receive a confirmatory steering label.

## Resource accounting and snapshots

Use `uv run --frozen python scripts/measure.py STAGE` instead of `uv run --frozen python run.py STAGE` to sample [CPU and system memory](https://psutil.readthedocs.io/en/latest/) and [GPU utilization and memory](https://docs.nvidia.com/deploy/nvidia-smi/) during a run. Extra options such as `--jobs 4` follow the stage. Readings are machine-wide snapshots, so concurrent jobs can appear in the same interval. The local dashboard shows current readings. The [progress report](../reports/progress.md) summarizes recorded intervals only.

Run `uv run --frozen python run.py report` to rebuild from local data. To publish while the queue is active, stage the intended records, source and report templates with Git, then run `uv run --frozen python scripts/render_staged.py`. This renders a temporary copy of the exact staged tree. Review and stage the generated outputs without adding newer responses to the same snapshot. The export never queries a policy or language model.

The [dataset release command](../scripts/release.py) mirrors a snapshot already merged into the GitHub main branch. For an additive update, `uv run --frozen python scripts/release.py --since PREVIOUS_COMMIT` selects changed filenames plus the dataset card. Use the GitHub revision linked in the previous dataset card. A file-backed [Git archive](https://git-scm.com/docs/git-archive) keeps the command length independent of the number of reader requests. Only committed changes are extracted for [Hub upload](https://huggingface.co/docs/huggingface_hub/en/guides/upload). Model files are published separately.

## Numerical verification

The [primary score check](../src/publication/primary_audit.py) runs offline when the locked numerical results are present. It recomputes all native per-reset errors from the archived trees and checks each saved rotation error vector against the combined matrix. To reproduce the crossed bootstrap, compute the rotated error minus the native error on each reset first, weight by the sampled counts, divide by the sampled baseline energy, and average equally over layers. This gives a second calculation of the same [registered estimand](../reports/preregistration.md#h1--primary-test-of-individual-neurons). It verifies aggregation without independently refitting every rotated tree. Layer intervals are descriptive. No layer is selected for a separate test.

## Reader verification

The [pre-test archive](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/ant-lock-v1) passed [an isolated replay](../results/ant-sb3/audit/lock.json). The [Hub copy](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability/blob/267de50c19e337ad11081c05adfe043fbbdf85f5/results/ant-sb3/freeze.json) was downloaded and compared byte for byte by SHA-256 before test execution.

To reproduce the separate [batch size diagnostic](../reports/experiments/ant/reader-diagnostic.md), run `uv run --frozen python scripts/measure.py single-calibrate` with the original local Ollama installation. The script rechecks the lock, pins the same reader with one pair per request and writes to `results/ant-single`. To inspect both sets of saved prompts without inference, run `uv run --frozen python scripts/single_reader.py --replay-only`. The intervention changes request grouping and answer length together. Its output cannot change the original language decision.

The [calibration audit](../src/publication/reader_audit.py) regenerates the validation-only poses, rounds the target field to the precision visible in the prompt, derives the correct sign, and reconstructs every stored response from raw [structured output](https://docs.ollama.com/capabilities/structured-outputs). It checks sign balance and the original [accuracy gates](../reports/preregistration.md#h2--do-words-predict-activity). The proportion of answers choosing the first item is an extra diagnostic. A constant side preference can achieve chance accuracy without reading anything. Report a failed calibration alongside the actual judgments and keep H2 inconclusive.

The [progress ledger](../reports/progress.md) initially extrapolates from the median reader calibration request. Once the blinded study begins, it uses request times from the last completed targets including their actual sparse and reversed controls. Neither estimate includes interruptions or initial data preparation. Inspect the [local monitor](http://127.0.0.1:18436/) for ongoing requests.

The [post-score audit](../src/publication/blind.py) requires a complete language panel. It verifies all raw reader prompts and answers, the independent start IDs, the hidden answer key, the sparse pairs and deliberate reversals. It reconstructs the shuffled accuracy from permutation indices and the interval from whole pair blocks. Counts of repeated sequences and A choices describe how the reader responds. They have no role in selecting neurons or deciding the outcome.

After verification the [blind answer explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#reader) allows inspection of every common question. Select either the native or the rotated panel. The recorded target and hidden response values appear beside the model's answer for checking. Only the printed observations and description entered the reader request. The no-description answer is shared across targets. The [display calculation](../reports/experiments/ant/reader-display.md) also bounds the observable gain using only the actual answers and the fixed shuffles. The separate deletion analysis leaves out one full question batch at a time to assess sensitivity to within-request dependence.

## System and process measurements

The [local monitor](http://127.0.0.1:18436/) counts saved outputs for each phase separately so that a simulator worker cannot hide a language worker or vice versa. A target counts after its complete answer record is written, independent of validity. Goal trials include all arms. The numerical comparisons count each layer and rotation, and the sensitivity fits count native and rotated bases. These progress bars count files. The [study summaries](../reports/summary.md) and integrity checks determine which records can support a finding.

The [stage wrapper](../scripts/measure.py) samples the whole computer with [psutil](https://psutil.readthedocs.io/en/latest/) and NVIDIA telemetry. Separate Windows process measurements use PowerShell 7 and [Get-Counter](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.diagnostics/get-counter). Run `./scripts/measure_reader.ps1 -WorkerId $worker -ServiceId $server -RunnerId $runner -Phase write` with the study process, dedicated Ollama server and its current inference child respectively. Update these IDs when changing models and choose `calibrate` or `judge` as appropriate.

The [sample window](../scripts/measure_reader.ps1) uses the [busiest GPU engine for the runner](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/) at each observation. The dedicated allocation comes from that runner’s GPU memory counter on this single-NVIDIA-GPU setup. CPU is the increase in accumulated processor seconds divided by elapsed time and logical processor count. The [sum of resident working sets](https://learn.microsoft.com/en-us/dotnet/api/system.diagnostics.process.workingset64) includes shared pages and excludes nonresident allocations. These Windows counters differ in definition from whole-system utilization. Adding or subtracting them across tools does not measure overhead.

After seeing implausible one-second Windows readings we also recorded a longer independent [counter window](../results/ant-sb3/timers/). The [sampler](../scripts/measure_engines.ps1) reads each GPU engine's cumulative running time at the beginning and end. Following the [Microsoft timer formula](https://learn.microsoft.com/en-us/windows/win32/wmisdk/timer-algorithm-counter-types), divide the change in active time by the change in clock time. The [calculation](../src/publication/usage.py) takes the largest whole-window fraction and rejects the interval if any engine falls outside the possible range. This cannot repair an earlier sample. CPU covers each group of processes and RAM uses their final resident working sets. The judge group includes the Gemma runner, service and client. The numerical fit and steering groups each include the corresponding CPU worker.

## Transfer source verification

Use `uv run --frozen python scripts/check_sources.py --download` to populate the shared `MODEL_DIR/policies` cache with the exact archives in [configs/transfer.json](../configs/transfer.json). Omit `--download` to work offline. The script regenerates [the source table](../reports/controller-sources.md) by verifying every pinned hash, inspecting the saved [SB3 state dictionaries](https://stable-baselines3.readthedocs.io/en/v1.5.0/guide/save_format.html) with the restricted PyTorch weights loader, and comparing affine tensor shapes with the input and action spaces. It uses [pickletools](https://docs.python.org/3/library/pickletools.html) to read the stored mean and variance without instantiating the saved Python wrappers. It never evaluates these actors.

The reference mechanics include [observation normalization](https://github.com/DLR-RM/stable-baselines3/blob/v1.5.0/stable_baselines3/common/vec_env/vec_normalize.py), [Swimmer’s time feature](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/common/wrappers/time_feature.py), the [ARS squashed action](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/ars/policies.py) and the [DDPG actor](https://github.com/DLR-RM/stable-baselines3/blob/v1.7.0/stable_baselines3/td3/policies.py). The archived [PPO](https://stable-baselines3.readthedocs.io/en/v1.5.0/modules/ppo.html) builds include prerelease versions. A related source release can guide the implementation but cannot certify exact runtime compatibility.
