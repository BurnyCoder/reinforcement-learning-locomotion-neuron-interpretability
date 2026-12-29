# Can we check a literal velocity claim without a reader?

**Exploratory analysis specified after reading the [fixed Qwen outputs](../../../results/transfer/car-ars/language/write/) and before opening the MountainCar ARS test.** This does not alter calibration, the [language test](../../transfer-protocol.md#numerical-and-language-comparisons), the candidate set or its interpretation.

For [unit 0](../../../results/transfer/car-ars/language/write/0000.json), Qwen predicts a stronger response for positive velocity. Its own high-response examples have negative velocity. For [unit 8](../../../results/transfer/car-ars/language/write/0008.json), the highest response in the examples also occurs at negative velocity. This time Qwen says the response is larger for negative velocity. Examples were selected by response, so neither observation estimates a test error.

## Fixed manual reading

Before measuring effects, use only the first `rule` field. Take statements asserting an unconditional response ordering between velocity signs, including statements assigning opposite response signs for opposite velocity signs. Exclude qualifications involving position, particular speeds, magnitude thresholds, or ambiguous sign predictions. Here is my interpretation of every eligible reply in the [ordered archive](../../../results/transfer/car-ars/language/frozen.json). Numbers identify the zero-based target in that file. The second panel uses random mixtures. This is a hand-coded subset, with no claim of independent raters or representative sampling.

| Predicted larger response | Native target IDs | Mixed target IDs |
| --- | --- | --- |
| Rightward | 0, 12 | 23, 25, 26, 29 |
| Leftward | 7, 8 | 21 |

Evaluate each statement on every eligible [test pair](../../transfer-protocol.md#paired-interventions) with opposite velocity at similar positions. Use the same saved activations and rotation as in the language inventory. One pair per reset, with the rightward state identified by velocity. Give a success for a strictly larger value on the predicted side, half credit for an exact tie and zero otherwise. Report ties, untied accuracy, mean difference in standardized responses in the predicted direction and per-target whole-pair percentile intervals. Compare the tree’s prediction on the same pair for native targets. Show every listed target, including failures. Do not select or pool results by accuracy. Intervals describe sampled resets, with no multiplicity correction.

This tests an ordering only. Neither sign classification nor the numerical value of the response is fully tested by an ordering. Similar positions still differ. The comparison cannot isolate a direct effect of velocity, establish the reliability of the writer on other units or rescue a failed reader.
