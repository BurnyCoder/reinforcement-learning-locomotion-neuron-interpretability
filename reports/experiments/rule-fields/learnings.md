# What information survives when the wording is removed?

The earlier reader failed to distinguish enough exact synthetic rules from their reversals. [PointMass](../pointmass/experiment.md) illustrates why the check matters. A small positive gain on the main task can coexist with poor performance on rules whose correct answer is known. A reader's error could come from the writer, the evaluator or both.

The [field comparison](../../field-protocol.md) tests an intermediate question. If the rule says a unit grows with velocity, we retain only “velocity”. We fit whether higher or lower velocity predicts the larger response using past examples. A rule that says the opposite would be scored identically. Even a strong result only tells us that the writer tended to name informative variables.

The exact reassignment comparison keeps the frequency with which Qwen chooses each field. That matters if, for example, speed is useful for nearly all units. The [automated enumeration check](../../../tests/test_rule_fields.py) demonstrates the identity on small blocks. Read the [design review](../../reviews/27-rule-fields.md) before comparing arms.

The [earlier estimates](experiment.md) show why both controls matter. In PointMass, a rule's own fields beat a shuffled assignment on average, yet the predictor using every field equally was more accurate. For MountainCar, both the native and rotated descriptions select informative variables. A comparison only against chance could conceal both facts.
