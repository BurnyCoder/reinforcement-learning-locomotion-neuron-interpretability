# Review of the Ant sensitivity analysis

**Question.** Does an advantage over orthogonal rotations also hold for other rule families and for random features? See [H1](../preregistration.md#h1--primary-test-of-individual-neurons), [the fitted alternatives](../../results/ant-sb3/secondary/), [scores and intervals](../summary.md#secondary-rule-comparisons) and the [interactive breakdown](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#sensitivity).

## What was independently checked

The [reproduction calculation](../../src/publication/alternatives.py) compares the original sample, primary errors and all common depth-three fits by start. It checks every saved basis against the aggregate matrices. It recomputes all point estimates and paired uncertainty intervals from per-start squared errors and replays the native formula coefficients directly in physical units. This last check does not evaluate rounded human-readable formulas. [Known-law tests](../../tests/test_secondary.py) cover the symbolic search and [independent tests](../../tests/test_alternatives.py) check the rendering path.

For the linear check, let D be the weighted training design, T the test design and Y the weighted target matrix. The linear map from training targets to test predictions is T times the pseudoinverse of D. Multiplication on the right by an orthogonal matrix Q commutes with this map. The new residuals equal the original residuals multiplied by Q. Their squared row norms are equal. We verify this separately per trip using the [least-squares fit](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). A large nonzero advantage here would indicate a mistake in implementation, weighting or aggregation.

Our first audit assumed the standardized responses would each still have unit variance after rotation. This is wrong for correlated neurons. Orthogonal rotation preserves the sum of variances. It can change the variance of each coordinate. The fitting code already used the measured discovery variance of each rotated target. The amended audit rebuilds the orthogonal matrices and the individual variances and checks the full validation selection again. The archived results and prespecified thresholds were unchanged.

The [random-feature calculation](../../src/locomotion/secondary.py) draws input directions in the original measurement units, normalizes their lengths and chooses thresholds using weighted discovery ranks. Ties can prevent an exact frequency match. The [report](../summary.md#secondary-rule-comparisons) includes the observed mismatch and estimates the uncertainty using paired starts and independent banks. Each bank has its own total energy in the denominator. The check recomputes both the scores and the interval.

## Interpretation and limitations

Across these rotations, changing the tree depth or using short formulas preserves the direction of the aggregate effect. Hiding the goal from the fitted tree lowers skill, even as the difference between native and rotated targets stays positive. The linear predictor has higher native skill than any tested tree. It can combine every input in a single prediction. The result about the learned axes depends on restricting the predictor family.

For the first layer, the untrained rectified features are easier to predict than the trained neurons. This contradicts a broader interpretation that the learned features must also beat easy-to-predict random nonlinear functions. A match on positive frequency does not balance scales of the raw observation coordinates, input weights, thresholds, correlation structure or task relevance. The comparison alone cannot isolate the effect of training. A causal training study would need the original initialization and a comparable training trajectory. This study uses already trained models only.

These secondary comparisons use a smaller rotation ensemble and reuse the test starts of the original analysis. Neither direction nor magnitude is independent replication. The intervals for alternative rules and individual layers are descriptive. No new significance gate was added after observing these results.
