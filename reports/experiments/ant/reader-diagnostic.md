# Does asking for one comparison at a time change the calibration result?

**Exploratory follow-up fixed after the failed reader calibration, before the held-out tests.** The [first run](../../../results/ant-sb3/audit/calibration.json) failed the exact-description and correct-versus-reversed criteria. With no description, the outputs always alternated between the two positions. This motivated one targeted diagnostic. It cannot change the [registered H2 decision](../../preregistration.md#h2--do-words-predict-activity). The main language panel will be run regardless of this follow-up.

[Batch Prompting](https://arxiv.org/abs/2301.08721) motivates testing the number of examples per request as a possible source of variation. [Oikarinen et al.](https://proceedings.mlr.press/v267/oikarinen25a.html) motivate sanity checks that ask whether the reader responds differently to good and bad descriptions. These studies concern different task distributions and supply no expected effect size for Ant.

## Question and prediction

Can the same local Gemma reader follow an explicit signed rule when it receives only one observation pair? If answering many pairs together is a material obstacle, exact accuracy should improve and answers should change more often when the rule is reversed. Failure would show that reducing the batch alone is insufficient under this format. It cannot establish that the reader or writer is incapable of the task in general.

## Procedure

- Replay the same validation-only synthetic observations, labels, correct and reversed descriptions, and no-description condition. Use the same weights, local server, model template, precision, pair order, stored observation fields, prompt generator, output grammar builder and deterministic decoding settings. The only intended change is one pair per request and the corresponding shorter answer array. Each request starts at pair one. The total context, position and potential cross-pair copying all change together. No new examples or instructions are added.
- Report all three accuracies, invalid positions, fraction of first choices and how often the answer changes under reversal. Compare exact accuracy to the archived batched answers on the same pairs. Also show the paired accuracy change in each of the eight signed-rule groups. These groups reuse synthetic validation observations, so the results are descriptive and conditional. No significance claim is planned.
- Use the original calibration thresholds for a descriptive pass. If any gate fails, end this diagnostic. Do not select prompt variants. Keep the main H2 result inconclusive in either case.
- If every gate passes, carry out one supplemental scoring pass using the same fixed unseen pairs, descriptions and assignment permutations. Include all native and rotation targets and the same no-description, reversed and sparse controls. Keep the original and new raw artifacts in separate directories. Report exploratory accuracy gains and paired intervals under the same definitions without promoting the comparison to a confirmatory test.
- No reader retraining or hosted service is permitted. The raw discovery data, primary numerical experiment and paired steering tests are independent of this diagnostic. Continue the main experiments during the diagnostic where resource limits allow.

## Result recorded after the diagnostic

The [paired comparisons](../../../results/ant-single/audit/change.json) show a larger response to the direction of the rule. The [validation audit](../../../results/ant-single/audit/calibration.json) found that exact accuracy improved but missed the threshold. Accuracy without a description also fell just below the lower limit. No second held-out language run qualifies. All [single-pair requests](../../../results/ant-single/language/calibrate/) are retained beside the separate [original archive](../../../results/ant-sb3/language/calibrate/). Rebuild the [comparison table](../../progress.md) with the [replay instructions](../../../docs/protocol.md#reader-verification).
