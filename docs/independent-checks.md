# Reproducing the scientific checks

The [review](../reports/reviews/independent-review.md) records the conclusions, input histories, sensitivity tests and commands. The [machine-readable evidence](../results/independent/) is separate from the original observations. There are three ways to check the work.

| What to check | Command from the repository root | Additional inputs |
| --- | --- | --- |
| Rebuild the comparison table | `uv run --frozen python scripts/verify_study.py --tables-only` | Committed evidence |
| Recompute archival analyses | `uv run --frozen python scripts/verify_study.py` | Full Git history and [restored transfer archives](transfer.md#full-trajectories) |
| Repeat controller checks and rebuild the publication | `uv run --frozen python scripts/verify_study.py --replay --render` | The above, [Ant reference packages](reference.md), [transfer setup](transfer.md) and verified checkpoints |

Use the [project environment](protocol.md#environment). The wrapper disables CUDA and simulator rendering and runs numerical checks in separate processes. It never schedules training, opens new reserved tests or contacts a language model. Missing inputs or a failed assertion stop the command. Correct the cause before treating the outputs as current. Report generation includes a fresh timestamp. Numerical equality and media preservation are the relevant checks.

## Additional setup for controller replay

Use the [reference setup](reference.md) through the installation into `artifacts/reference_packages`. Stop before `run.py reference` to leave the existing reference records alone. Then fetch the [original ZIP](https://huggingface.co/BurnyCoder/GoalReachAnt/tree/70fa37e7162f2dd750f16b9b4c56c3673b9b6106) into the directory specified by `MODEL_DIR` in `.env`. The [replay](../src/supplement/replay.py) verifies the ZIP before constructing either actor. The extracted weights alone are insufficient.

With the default model directory and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), run these commands from a disposable full checkout. The transfer setup regenerates source and import reports. Use the same checkout for the [full trajectory restoration and verification commands](../reports/reviews/independent-review.md#reproduce-the-review).

```powershell
hf download BurnyCoder/GoalReachAnt GoalReachAnt_model.zip --revision 70fa37e7162f2dd750f16b9b4c56c3673b9b6106 --local-dir artifacts/models
uv run --frozen python scripts/check_sources.py --download
uv run --frozen python scripts/transfer_setup.py
```

## What to inspect after rebuilding

- Compare the [main figure](rule-effects.svg) with the [independently recomputed estimates](../reports/reviews/independent-neuron-claims.md). Check that negative estimates remain visible and that the practical margin is distinguished from zero.
- In the [explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/), switch between native and rotated descriptions, inspect a tie and a constant unit, and compare the raw request with the displayed observations. Check that failed reader calibration stays visible.
- Change policies, inspect the controls and select a neuron with a signed command projection. A positive component along the direction of the donor command can coexist with a larger distance from it.
- In the [goal comparison](goal-switch.html), change both the warm-up and the hold level. Check the URL, the current target and the sampled maximum. In the [Ant viewer](replay.html), change cameras and seek to release. Compare the marked start and time to the [film records](../reports/reviews/independent-film-levels.md).
- In [MountainCar](ars-replay.html), switch from the filmed visit to a reversed example and a timeout. At the original time limit the car must stop without an invented arrival. Check the command, velocity and turnaround labels.
- At desktop and mobile widths check that the plots fit, links open the intended examples and control changes do not leave a stale trajectory. The browser scripts under `scripts/check_*.py` use Playwright with software rendering. They read study data without invoking a controller.

The local dashboard is optional for these checks. The browser scripts can use an isolated static server serving only `docs/`. For movie seeking, use a server that supports byte ranges. For example, with Chrome installed, run the following command against the site root.

```powershell
$site = 'https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/'
foreach ($check in 'explorer','examples','films','circuit_viewer','goal_switch','hopper','replay') {
    uv run --no-project --python 3.11 --with playwright python "scripts/check_$check.py" $site
    if ($LASTEXITCODE -ne 0) { throw "Browser check failed for $check" }
}
```

Run the browser checks from the same revision as the deployed site. The [explorer test](../scripts/check_explorer.py) and [film test](../scripts/check_films.py) compare displayed values to the local release. For the CPU audit the tests also ran against a local copy. The [release geometry check](../scripts/check_release.py) reconstructs displayed measurements from saved poses with MuJoCo. Running that script directly writes [its report](../results/film-release/audit.json), so use a separate checkout when repeating it.

To compare this release against the pre-audit [source snapshot](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/c45201ae), use these read-only Git checks. The first should show only additions under `results/independent/`. The second should report no changes to the archived media or plots.

```powershell
git diff --name-status c45201ae HEAD -- results/
git diff --exit-code c45201ae HEAD -- 'docs/*.mp4' 'docs/*.gif' 'docs/*.png' 'docs/*.svg' docs/poses/
```
