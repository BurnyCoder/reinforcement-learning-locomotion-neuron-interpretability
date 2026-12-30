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

## When did the sampling grid miss changes?

This is a post hoc diagnostic. We had seen the first departures and counts in the full recordings, including Hopper. We retain all discovery-constant neurons that ever depart in any split. For every affected neuron and split, count observed changes strictly between the first two scheduled frames in each trip, and store the complete histogram by pre-action frame. Trip horizons may differ. The first interval is a descriptive choice motivated by Hopper’s early examples. We do not infer periodicity.

Keep the first and last frame fixed and replace the remaining scheduled frames by a uniformly chosen subset of the same size, without replacement within a trip. If an endpoint differs from the original discovery reference, detection is certain. Otherwise, among M interior positions containing d departures, the probability of detecting at least one with k draws is 1 − C(M−d,k)/C(M,k). With no departure it is zero, including trips with one frame. Sum those probabilities over the recorded starts to obtain the expected number of trips on which the unit would be seen to differ. Compare with the actual grid on the same starts. This conditional expectation is exact up to floating-point rounding. It is not a forecast of the number of active units in a new study. We condition on the original roster, so the comparison favors an alternative on discovery by construction.

[Statistics Canada](https://www150.statcan.gc.ca/n1/edu/power-pouvoir/ch13/prob/5214899-eng.htm) discusses how a fixed interval interacts with ordered observations. Our endpoint grid is deterministic. The comparison uses the [hypergeometric law](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html). [Tests](../../tests/test_sampling_times.py) enumerate combinations for short trips. The [calculation](../../src/publication/sampling_times.py) needs no additional model evaluation and cannot change H1.

## Cross-check against the recordings

I reconstructed activity from positive values in every [Hopper](../../results/transfer/hopper/test/archive.json) and [Ant](../../results/ant-sb3/test/) frame in each affected split, independently of the stored reference subtraction. The reference was zero for each affected unit. The per-step histograms, detections at rounded grid positions and departures before the second sampled frame agreed. The expected counts agreed with the survival probability from [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html). The previously published Ant audit was identical after removing the new timing fields. Endpoint hits must always be detected. A test fixture initially put an undetected pulse at the final decision. The chart correctly rejected it. The [revised test](../../tests/test_sampling_times.py) checks that rejection and an actual interior miss.

The [Hopper chart](../../docs/hopper-activity.svg) enlarges the opening decisions, counts every later active frame separately and keeps all affected units. The [complete table](../experiments/activity-sampling/experiment.md) shows that the original grid detected more neuron and trip pairs than the conditional random expectation on the Ant test, and fewer on Hopper. No general sampler ranking follows. [Hopper’s opening burst](../../results/transfer/hopper/language/write/0428.json) illustrates missing evidence in the explanation prompt. The [causal follow-up](../experiments/hopper-hold/experiment.md) tests the omitted response separately.

## Walker completes the inventory

In [Walker](../../results/activity-sampling/walker.json) every discovery response varied on the sampled grid. The check has no discovery constants to follow in this policy. That leaves open the sensitivity of explanations of *varying* units to when they are sampled. The [earlier findings](../experiments/activity-sampling/experiment.md) remain conditional on the corresponding sampled units and reset distributions.
