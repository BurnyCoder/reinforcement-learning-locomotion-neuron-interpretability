# Independent reconstruction of the neuron tests

The [calculation record](../../results/cpu-release/readers.json) reproduces the primary Ant tree advantage, failed reader calibrations and short swap results. A separate check found that rounding hid physical differences in some PointMass questions. The original scores and all archived trials remain intact.

## What the PointMass reader could see

The [prompts](../../src/transfer/prompts.py) display each field to five decimal places. Across the [common test pairs](../../results/transfer/pointmass/language/judge/inputs.json), 9 of 32 pairs had equal printed numbers when treating both signs of zero as the same value. In 3 pairs, even the strings of field values were identical. See [an actual request](../../results/transfer/pointmass/language/judge/0000/00.json), the [unrounded sample](../../results/transfer/pointmass/test/sample.npz) and the [answer key](../../results/transfer/pointmass/language/judge/truth.json).

Those numerically equal pairs contained 4,038 comparisons with unequal hidden responses across both bases. The pairs with identical strings alone contained 1,266. These are target-by-pair counts. A difference in hidden response does not imply a visible difference in the prompt.

| Panel | Basis | Pairs | Assigned | Shuffled | Gain in percentage points |
|---|---|---:|---:|---:|---:|
| Original | native | 32 | 50.297% | 50.045% | +0.252 |
| Original | rotated | 32 | 50.287% | 50.047% | +0.240 |
| Post hoc | native | 23 | 49.948% | 49.854% | +0.093 |
| Post hoc | rotated | 23 | 50.239% | 50.085% | +0.154 |

The **post hoc** rows retain only pairs whose printed observations differ numerically. They reuse the original answers, within-layer permutations and tie credit, without asking the reader again. Removing pairs also changes which parts of the movement are represented. This comparison cannot isolate a causal effect of rounding. It has no new significance test. [Calibration failed](../../results/transfer/pointmass/language/calibrate/calibration.json) even with the [early validation window](../amendment-02.md), so neither panel establishes that the descriptions are useful.

## Evidence and limits

Run `uv run --frozen python -m scripts.recheck_readers` from the checkout. The [script](../../scripts/recheck_readers.py) uses the [original Ant protocol](../preregistration.md), [engineering amendment](../amendment-01.md) and [transfer design](../transfer-protocol.md). It works directly from stored data without policy or language inference. [Synthetic tests](../../tests/test_recheck_readers.py) exercise ties, signed zeros, tree thresholds and directional projections.

- **Separation.** Check frozen result hashes, allowing the recorded line-ending convention for text. Check that body reset seeds for pilot, discovery, validation and test do not overlap within each controller. This does not establish independence across training seeds.
- **Numerical prediction.** Recalculate discovery moments, follow the frozen native [tree branches](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) and average squared errors within trips. Check rotated losses against each stored bank and recompute the crossed intervals. These checks do not refit rotated trees. The [Ant advantage](../../results/ant-sb3/rules/summary.json) concerns this rule family and checkpoint. The [PPO car](../../results/transfer/car-ppo/score/summary.json) had the opposite sign, and the [PointMass interval](../../results/transfer/pointmass/score/summary.json) included zero.
- **Language.** Verify the discovery observations and frozen descriptions for 4,872 native and control targets, reconstruct the held-out labels including the first [orthogonal rotation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html), and read the raw common-panel choices. Compare assigned and permuted scores with the registered paired resampling. The [Ant calibration](../../results/ant-sb3/language/calibrate/calibration.json) and separate [single-pair diagnostic](../../results/ant-single/language/calibrate/calibration.json) both failed. Pairs in one request share prompt context, so pair-level intervals may miss dependence among the answers. This check covers the common panels and synthetic calibrations. It does not rescore auxiliary sparse panels.
- **Interventions.** From recorded trajectories and bounded commands, recompute both directions of each swap, check no-change and whole-layer actions, rebuild discovery selection and matched peers, and resample whole resets for the selected contrasts. The [Ant short swaps](../../results/ant-sb3/steering/test/summary.json) fail the joint criterion. Transfer projections measure changes toward the donor command. They do not measure improvement in the task. The [ARS car](../../results/transfer/car-ars/edits/test/summary.json) lacks a match for one planned start, which remains outside the conditional estimate.

The [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) describes paired resampling. The [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) calls for identifying the source of variability. The interval calculations here condition on the trained agents and fixed protocols. They do not turn repeated observations into independent model training runs.
