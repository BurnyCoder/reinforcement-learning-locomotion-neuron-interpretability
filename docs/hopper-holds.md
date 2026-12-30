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
