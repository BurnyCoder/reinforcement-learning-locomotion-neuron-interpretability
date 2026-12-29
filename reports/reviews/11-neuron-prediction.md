# Review of the primary neuron prediction result

[Registered H1](../preregistration.md#h1--primary-test-of-individual-neurons) · [Frozen inputs](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/ant-lock-v1) · [Measured score and intervals](../summary.md#h1--individual-neurons-versus-rotations) · [Source matrix](../../results/ant-sb3/rules/comparison.npz)

## What passed

Under the specified tree complexity, the network's own coordinates had higher prediction skill on average than uniformly rotated coordinates. The lower endpoint exceeded the prespecified practical threshold. The gap was largest at the first layer. The layer comparisons are descriptive. Some individual rotations did better than the original final layer. Neither the layer ordering nor uniform superiority across layers, policies and prediction methods was a primary hypothesis.

## Independent calculation

[Rule replay](../../src/publication/heldout.py) routes each archived observation through the fitted splits after converting input values to single precision, following [scikit-learn's tree semantics](https://scikit-learn.org/stable/modules/tree.html). It checks that the original per-trip errors and baseline energies equal those in the saved comparison. The [bootstrap audit](../../src/publication/primary_audit.py) also checks every individual [rotation error vector](../../results/ant-sb3/rules/errors/). If any of these checks fails, the report does not render.

For a layer, let B denote the sum across starts of within-trip mean squared standardized response norms. For each bank, first subtract the native squared error from the rotated squared error within each start. Average those paired differences over banks and sum over starts. Dividing by B gives the gap in prediction skill because every orthogonal rotation preserves squared length. The verification averages these gaps equally over layers, applying the same reset and bank multiplicities to every method in each bootstrap draw. This changes the arithmetic order relative to the original ratio calculation. The result and both interval endpoints agreed. This checks aggregation and rule evaluation. It does not independently retrain every rotation or turn one actor into multiple training seeds.

## What could distort the estimate?

After seeing the low last-layer score I added a [deletion analysis](../../src/publication/influence.py). It drops each start once from every method, recomputes each denominator and retains the original layer weights. The [result table](../summary.md#h1--individual-neurons-versus-rotations) reports the full range. The [missed trip](../../results/ant-sb3/test/trips/0070-actor.json) contributed the largest single share of baseline energy in every layer. Its contribution exceeded half in the last layer. The overall sign survived every single deletion. Deletion ranges are descriptive, not confidence intervals. The original result retains every start.

The pooled ratio gives units with large standardized deviations more influence. Extreme out-of-sample activations can drive a layer score even with equal sampling weights. Read the per-neuron median, number of negative scores and previously constant units that varied on new trips alongside the aggregate. A fixed depth can favor sparse, axis-aligned responses. Controls for tree depth, feature coordinates and random rectified features address some of these alternatives. They cannot establish that reinforcement learning caused a difference without a matched training experiment.

## Conclusion

The result supports a relative prediction advantage for this actor under the registered procedure. Many individual units remain poorly predicted. Description quality and the physical role of a neuron each require additional evidence. The failed reader calibration stays inconclusive.
