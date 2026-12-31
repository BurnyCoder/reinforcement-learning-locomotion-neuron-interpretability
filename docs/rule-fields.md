# Reproducing the observation-name comparison

This offline calculation reuses the saved Qwen answers and the common blind pairs. It does not call either local language model. Keep the main [reader result](../reports/summary.md) and its validation decision alongside this diagnostic. See the [design](../reports/field-protocol.md) and [implementation checks](../reports/reviews/27-rule-fields.md).

## From a saved study

Use the repository's `uv` environment. In PowerShell, from the project root, choose a completed key from `ant-sb3`, `car-ars`, `car-ppo`, `pointmass`, `swimmer`, `hopper` or `walker`. Use the same single-thread numerical settings as the original reader.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$key = 'ant-sb3'
uv run --frozen python scripts/rule_fields.py freeze $key
uv run --frozen python scripts/rule_fields.py score $key
uv run --frozen python run.py report
```

The [transfer samples](transfer.md) use the already selected frames and the original first rotation. Ant uses all recorded test observations to recover the common pair indices. The [frozen sampling code](../src/locomotion/rules.py#L244-L267) includes the initial observation when a trip ends at reset. Its earlier description of every row as a pre-action frame misses this case. [Check the reset records](../reports/reviews/fields-evidence.md). These observations support comparisons of responses even when the policy took no action.

The scoring command checks that the labels and reset order match the original H2 artifacts. An isolated checkout must contain the selected key's committed discovery, test, rules and language records. The script refuses to recreate a missing prospective field plan after test data exist.

## In a new study

After writing the descriptions, run the freeze command first. Commit and mirror the plan before collecting the new policy’s held-out episodes. Score only after the corresponding judge has finished and the common labels are present. Repeated commands validate the stored outputs without overwriting them.

## Reading the files

The plan in `results/rule-fields/<key>/freeze.json` indexes each literal field list into the ordered vocabulary `names`. Each sign row corresponds to one target, in the same order as the original language inventory. All native layers precede the corresponding rotated layers. The [score file format](../src/supplement/field_inventory.py) records the mean accuracy per target, the starts in each pair and the gains for each common pair. The exact random-assignment baseline can sometimes be strong because the predictor still receives that neuron's fitted sign for any field it uses. A positive paired difference measures the extra information in which list was assigned.

A score of one half is neutral. It can reflect ties, missing names or cancellation between right and wrong guesses. See the field list and the signed values before interpreting it.
