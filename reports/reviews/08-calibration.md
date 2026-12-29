# Review of the validation reader before held-out evaluation

## Could a formatting error explain the result?

I checked the [validation requests and answers](../../results/ant-sb3/language/calibrate/) against the saved observations using a [separate reconstruction](../../src/publication/reader_audit.py). It derives the choices from the displayed numeric values and direction of each rule, checks each pair in order and calculates the thresholds independently. All requests completed, the output lengths agree and all positions decoded. The [raw counts, token ranges and condition scores](../../results/ant-sb3/audit/calibration.json) make response truncation or a simple parser error an unlikely explanation.

## Does success on the output schema imply understanding?

No. The known-rule result misses both [preregistered requirements](../preregistration.md#h2--do-words-predict-activity) on accuracy and sensitivity to reversing the rule. The no-description score alone passes. Position choices are nearly balanced, but inspecting the order reveals a repeated alternating pattern across the no-description requests. Reversing the rule usually leaves the answer unchanged. These pattern checks were motivated by the observed failure. The [score table](../summary.md) retains the original result. A poor judge can mask useful writing and can assign credit to artifacts. Neither useful nor useless neuron descriptions follow from this validation experiment.

## What should remain fixed?

The [manifest](../../results/ant-sb3/freeze.json) includes the raw prompt digests, selected candidates and numerical fits. Before starting the held-out comparison, replay the lock from the committed files with [verify_snapshot.py](../../scripts/verify_snapshot.py). Score the original reader on the entire panel as planned. The [single-pair diagnostic](../experiments/ant/reader-diagnostic.md) is exploratory and uses a separate output directory. It cannot change the conclusion about the original reader. This separation follows the motivation for checking evaluators against known examples in [Oikarinen et al.](https://proceedings.mlr.press/v267/oikarinen25a.html).

## Other limits

The [resource sample](../../results/ant-sb3/usage/) contains implausible process GPU utilization readings. The report withholds this whole process-level interval. Device-wide utilization includes unrelated programs. Neither measurement is a dedicated energy or cost estimate. The validation latency gives only an approximate lower planning estimate for the main comparisons, which use different text and additional controls.
