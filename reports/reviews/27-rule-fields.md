# Reviewing the field-only diagnostic

## Before calculating study scores

**Question.** Could a correct list of observations still give a high score with a wrong verbal explanation? Yes. Reversing the wording without changing any names leaves this calculation invariant. The [protocol](../field-protocol.md) fixes this weaker claim before Swimmer writing and keeps the [original reader decision](../preregistration.md#h2--do-words-predict-activity). A positive score cannot repair failed calibration.

**Assignment check.** Write each list as a vector of weights with total mass one if it contains a name and zero if it is empty. The accuracy advantage over one half is linear in those weights for a fixed target, comparison pair and direction matrix. The mean advantage over a uniform permutation is therefore the advantage under the layer's average vector. Keeping the receiving target's sign estimates prevents the control from being penalized for a different neuron's direction. The [small-block tests](../../tests/test_rule_fields.py) enumerate assignments and require zero advantage for identical lists, including ties. They also check tokens with common prefixes and unequal trip lengths.

**Leakage and precision.** The [inventory](../../src/supplement/field_inventory.py) uses only discovery values to fit signs and refuses new prospective selection after opening the test. The [replay checks](../../tests/test_field_inventory.py) bind the writer's raw text to its frozen inventory and reject changed discovery data. The test compares complete labels and the original independently chosen pairs. It uses raw numeric fields, so tiny differences lost in the printed prompts can be used by the statistical predictor. It receives substantially more evidence than the writer or reader. Do not rank it against Gemma as if the inputs were the same.

**Interpretation.** Some observations are correlated, and a name can appear in a denial or a conditional statement. A useful nonlinear dependence may yield no signed association. A control field can be informative about several targets, including untrained mixtures. Intervals describe reset-pair variation for fixed checkpoints and fixed field selections, without uncertainty over training seeds, prompts or fitted signs. Only the Swimmer native contrast has a prospective decision. Report all earlier policies as retrospective.

## Earlier policies

The [Ant estimates](../../results/rule-fields/ant-sb3/summary.json) show a small positive difference over shuffled field lists. Its native versus rotated interval includes zero. Both [ARS](../../results/rule-fields/car-ars/summary.json) and [PPO](../../results/rule-fields/car-ppo/summary.json) hill-climbing policies show larger positive selection gains in both bases. The native versus rotated difference remains unresolved in each. For [PointMass](../../results/rule-fields/pointmass/summary.json), the rotated selection gain exceeds the native gain. Using all the fields uniformly beats the assigned names in both bases there. A small gain over reassignment need not justify choosing the restricted predictor. These checks are retrospective.

## Swimmer before test

The [frozen field inventory](../../results/rule-fields/swimmer/freeze.json) records the lists and discovery signs after the [writer](../../results/transfer/swimmer/language/frozen.json) completed. The calibration failure limits what the original language test can show. It has no role in the [separate test of variable choices](../field-protocol.md). The latter uses observed names and signs fitted outside the test. Even a positive result cannot show that Qwen predicted the correct direction.

## Swimmer result

The [designated comparison](../../results/rule-fields/swimmer/summary.json) failed. Using the names in each native rule scored slightly below reassignment. The point estimate contradicts the prediction but the interval includes zero. A uniform choice across all fields had higher observed accuracy than the assigned lists. The descriptive native minus rotated gain is negative, with an interval below zero. This says little about the truth of the written instructions because it uses fitted signs. Keep the [failed reader calibration](../../results/transfer/swimmer/language/calibrate/calibration.json) separate.

## Hopper before test

Freeze [Hopper’s literal field choices](../../results/rule-fields/hopper/freeze.json) for the complete [writer inventory](../../results/transfer/hopper/language/frozen.json), including constant targets. The [specified comparison](../field-protocol.md) keeps every target. Constant discovery responses have no usable covariance sign and receive half credit. Literal coverage alone cannot show whether a name helps prediction. Swimmer remains the sole designated test of the field-selection hypothesis.

## Hopper held-out diagnostic

On the [locked pairs](../../results/rule-fields/hopper/summary.json), the names in native rules gave greater accuracy than either reassigning lists or choosing uniformly from all inputs, using the direction estimated on discovery. The interval for the gain over reassignment excluded zero in native coordinates, and the interval for the native advantage in that gain also excluded zero. The rotated gain alone had an interval spanning zero. This is a descriptive result from [one checkpoint](../experiments/hopper/experiment.md) with many correlated features. It cannot repair the prespecified Swimmer result. [Gemma failed calibration](../../results/transfer/hopper/language/calibrate/calibration.json) and the language comparison remained inconclusive. The [full recordings](../experiments/activity-sampling/experiment.md) also show how Qwen could receive a constant panel for a varying unit.

## Walker before test

I checked the [literal field inventory](../../results/rule-fields/walker/freeze.json) against the [saved writer outputs](../../results/transfer/walker/language/write/). It covers both native and rotated descriptions. Some rules name no field by its exact identifier. Keep those rules in the denominator with chance credit, and preserve the original discovery signs. This check is descriptive. Swimmer remains the prespecified policy for this comparison. The [reader calibration failure](../../results/transfer/walker/language/calibrate/calibration.json) is a separate limitation.

## Walker results

The [scored field test](../../results/rule-fields/walker/summary.json) has slightly higher native accuracy than shuffling the input lists within layers. Its interval includes zero. A uniform choice across all inputs had higher accuracy than the assigned lists in both bases. The native minus rotation contrast is also uncertain. These are descriptive estimates, separate from the [failed language reader](../../results/transfer/walker/audit/reader.json) and from the prespecified Swimmer question. In particular a field missing from the literal text can still be described in other words.
