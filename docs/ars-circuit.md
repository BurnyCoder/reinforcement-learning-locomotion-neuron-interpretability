# Replaying the shallow MountainCar circuit

[Protocol](../reports/ars-circuit-protocol.md) · [Study design](../reports/plan.md) · [Independent checks](../reports/reviews/37-ars-circuit.md) · [Source actor and task](transfer.md)

Use the [transfer setup](transfer.md#reproducing-the-transfer-setup) in a checkout with the original discovery and validation archives. The commands below run from the project root on PowerShell. No local language model, cloud account or additional training is required for this comparison once the pinned controller is available. The [original weights](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/tree/b073bb92555e8d2c32ab2b0f5e84c50789d76d63) are checked at each load.

## Construction

To reproduce from scratch, use the code release immediately before the first circuit results in a separate worktree. Keep any published results intact. In a checkout with a published lock use verification instead. Results are immutable once frozen.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
uv run --frozen pytest -q tests/test_ars_circuit.py tests/test_circuit_trials.py
uv run --frozen python -X utf8 scripts/measure.py ars-circuit fit --jobs 5
```

[The runner](../scripts/ars_circuit.py) verifies the original trips and computes the exact contributions of each path on discovery pairs. It fits [explicit rules](../src/ars_circuit/fit.py), evaluates [both replacement curves](../src/ars_circuit/model.py) on validation, and publishes the selected version to a local lock file. The lock includes the complete deployment configurations, the selected hidden formulas and a SHA-256 manifest. The physical simulator, source inputs, all rules, selection code and trials are bound. Publish this lock and verify its content on both hosts before proceeding. No circuit reset occurs in this phase.

## Independent assessment

Use the SHA-256 of the already published LF file `results/ars-circuit/freeze.json`. In a clean checkout the following obtains the local digest for comparison. Check it against the release. A reproduced fit on different numerical libraries might create a different lock. Keep it separate from the published test.

```powershell
$sha = (Get-FileHash results/ars-circuit/freeze.json -Algorithm SHA256).Hash.ToLowerInvariant()
uv run --frozen python -I scripts/ars_circuit.py verify --lock-sha $sha
uv run --frozen python -X utf8 scripts/measure.py ars-circuit assess --lock-sha $sha --jobs 5
```

Verification reads files only. Assessment refuses to run over a completed result. To replay from the original lock, check out the freeze revision before the assessment. Log files are in `logs`. The last completed reset is in `results/ars-circuit/status.json`, with resource samples alongside it in `resources`. An interrupted pre-publication phase can restart from its beginning with the same code and streams.

## Records and measurements

The [worker](../src/ars_circuit/worker.py) keeps a whole reset in one process. It saves an archive per start and an ordered `trials.json` per split. Discovery archives contain edge comparisons. Validation and reserved archives add each controller's shared-state predictions, actions on its own trip, and both matched suffix command sequences with and without suppression. The reserved files also include each original observation, all hidden values, the motor command, reward and next state, plus the velocity perturbations for the nominated comparison. Use `numpy.load(path, allow_pickle=False)`.

The [path tests](../src/ars_circuit/paths.py) order the two recipients by decision index and store the units in layer order. Pairwise interactions follow `numpy.triu_indices(width, 1)`. The first index of each path array distinguishes the two directions. Reversing the direction of a comparison changes its reference command. The donor projection uses the sign of the original donor minus recipient command. A tied command gives zero. Within-start means feed the [paired estimates](../src/ars_circuit/stats.py).

In `rules.json`, each response has a complete candidate list. Read the selected index before interpreting its formula. Coordinates are raw position then velocity. A formula adds its intercept to the weighted sum of its listed terms, then applies the response domain constraint. An internal tree node stores the input index, threshold, left child and right child. A scalar leaf returns its value. Take the left branch on equality. In `curve.json`, a head lists its intercept before the coefficients in wire order. Partial replacements retain the original output weights. Read the [rejection rule](../reports/ars-circuit-protocol.md#outcomes-and-rejection-rule) before comparing outcomes. Only the chosen version can support acceptance.

## Checking outcomes without loading the actor

The corrected construction starts at [this pre-fit revision](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/625ca80b). It verifies the first attempt’s fit hashes before repeating the validation rollouts. The early [reset precision failure](../reports/reviews/37-ars-circuit.md#first-restart-check-stopped-the-run) is retained separately and contributes no trials to the selection.

The [independent replay](../src/publication/circuit_checks.py) uses the published motor sequences and the equations of the [original Gym implementation](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py). It does not import the actor, simulator or selection code. This checks dynamics, return, time budget, shared-state error, intervention delays, matching denominators, paired success limits and the decision implied by the stored confidence limits. It does not independently recover which controller generated a command.

```powershell
$env:PYTHONPATH = 'src'
uv run --frozen python -m publication.circuit_checks validation
uv run --frozen python -m publication.circuit_checks circuit
uv run --frozen python -X utf8 run.py report
```

The circuit check requires the assessment files. The [full curve](ars-circuit.svg) always uses validation only. The estimates, scores, plots and study ledger are generated from the same raw results.

## How the illustration will be chosen

For a reserved-start comparison, take the difference between the two suppression delays, replacement minus original, at each matched visit. Show the visit nearest the median of those differences, with ties resolved by ascending start and then visit. Include negative changes, ties, long delays and timeouts in the ordering. The timing starts at the same recorded recipient state in all four panels. Retain the original elapsed episode time. A frozen car must say whether it arrived or ran out of time. This is a choice of illustration only. The statistical comparisons weight each start equally and keep both visits together.
