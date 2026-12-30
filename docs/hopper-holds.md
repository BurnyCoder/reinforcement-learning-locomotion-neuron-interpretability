# Verify the complete-trip Hopper controls

Start with the [transfer setup](transfer.md). Restore the pinned actor and the converted Hopper XML. Use the same frozen lockfile and archived package versions as the previous trial. No language model or network service is needed to score saved data. The [design](../reports/hopper-hold-protocol.md), [review](../reports/reviews/34-hopper-holds.md) and [locked input record](../results/hopper-hold/freeze.json) precede the new starts.

Run from the root using the local project environment.

```powershell
uv run --frozen python -I scripts/hopper_hold.py verify
uv run --frozen python scripts/measure.py hopper-hold collect --jobs 4
uv run --frozen python -I scripts/hopper_hold.py score
```

The verify command checks code, input records, the discovery sample for the missed burst, peer selection and seed separation. The collect command reuses complete blocks with the same signature. If you have the complete archive, scoring alone recomputes all checks on the saved data. Use a fresh checkout of the [protocol release](../reports/hopper-hold-protocol.md) with its lock but no trip files for a full simulation. Each worker loads one copy of the actor and uses a separate environment.

Every archive contains the arm names in execution order, root positions, bounded commands, environment rewards, terminal flags, durations, activation change magnitudes and any negative hidden values after intervention. We retain all joint positions for the original branch, the first second-layer dense control and the corresponding held neuron. Commands and rewards after a fall are zero padding. Coordinates are extended with the final pose while the elapsed time denominator stays fixed. The recorded burst is the intact policy's activation before each command. A first difference index of −1 means no command exceeded the tolerance on the common recorded array.

The average over matched peers or dense changes is computed separately for each body before comparing interventions. [The analysis](../src/hopper_hold/analysis.py) checks for nonfinite outputs and early stopping errors, exact sham replay and agreement with the environment reward equation before scoring.

## Checking the film

The [independent audit](../scripts/audit_hopper_hold.py) reconstructs displacement from recorded rewards and bounded commands. The [movie](hopper-speed.mp4) uses the trip nearest the median effect of holding the second-layer candidate at zero. All three lanes share one horizontal scale. The full vertical lines mark distances, and the white dots track torso position. The purple lane is the first dense control for that candidate.

```powershell
uv run --frozen python -I scripts/audit_hopper_hold.py
uv run --frozen python -I scripts/hopper_movie.py
uv run --frozen python run.py report
```

With the [dashboard](../scripts/dashboard.py) serving the rebuilt site at the address below, check the video, clock and paired values for both neurons with Chrome.

```powershell
uv --system-certs run --isolated --no-project --with playwright python scripts/check_hopper.py http://127.0.0.1:18436
```
