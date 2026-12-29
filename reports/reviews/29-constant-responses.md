# How much activity can sampling miss?

The [original protocol](../preregistration.md#h1--primary-test-of-individual-neurons) excludes responses that are constant on the discovery sample from the primary comparison. It retains them in the inventory and calls for reporting any later variation. The primary roster and exclusions remain fixed. This is a retrospective measurement check, added after seeing the existing sampled counts in [Ant](../summary.md) and [PointMass](../experiments/pointmass/experiment.md), and before the Hopper test. There is no new acceptance criterion.

[Sokar et al.](https://proceedings.mlr.press/v202/sokar23a.html) use a normalized average magnitude with a threshold to assess dormancy. We ask about exact equality to the discovery value over an observed set of inputs. A constant nonzero output qualifies for this audit. We cannot infer death, redundancy or lack of causal influence from this property.

## Check

1. Reconstruct the fixed sample of states per start from each original controller trajectory. Include the initial observation for an Ant trip that ends at reset. Check the original file hashes, every sampled hidden vector, the start order, dimensions and stored discovery mask.
2. Keep the same list of neurons and the same reference values across discovery, validation and test. For each, record the number of differing observations and starts as well as the first witness. Even a single representable change counts. Separately report variation within a split. A new constant value can differ from the reference without varying within that split.
3. Compare the sampled frames with all recorded frames on exactly the same trips. The latter contain the former. Their difference describes what subsampling missed on those trips. It is not a comparison of independent samples. Report each controller separately without a significance test or a claim about unseen policies.

The [script](../../scripts/audit_activity.py) reads saved trajectories and never changes the rule input files. Run it only on a completed evaluation. Use [the transfer archive instructions](../../docs/transfer.md) to fetch the corresponding full trajectories first. The [checks](../../tests/test_activity_sampling.py) include a missed pulse, a changed constant, a zero-width mask, a reordered observation and a nonfinite value.

## What the recordings show

The [full Ant recordings](../../results/activity-sampling/ant-sb3.json) contain changes on the discovery trips themselves, including [a brief response on an intact trip](../../results/ant-sb3/discovery/trips/0081.npz). The [PointMass record](../../results/activity-sampling/pointmass.json) shows no departures among its sampled constants. See the [complete per-policy table](../experiments/activity-sampling/experiment.md). The initial classification still determines which coordinates enter the primary estimation. The full audit is deliberately separate.
