# What the observation names and sampled activity can establish

**The designated Swimmer comparison did not support useful name selection.** The [recomputed native accuracy difference](../../results/cpu-release/fields.json) was negative and its paired interval included zero. Positive estimates on other policies remain descriptive. The reconstruction also reproduced the [reported activity counts](../experiments/activity-sampling/experiment.md) for all policies.

The [reconstruction](../../scripts/recheck_fields.py) uses the unedited trajectories, archived answers and original random streams. It does not import the study's scoring or sample-counting code. Reproduce the comparison records with `uv run --frozen python scripts/recheck_fields.py` after restoring the [full recordings](../../docs/activity-sampling.md). The script requires the full discovery, validation and test splits. No model executes.

## What contributes to a score

The [observation-name protocol](../field-protocol.md) specifies Swimmer's native responses as the designated contrast. The [protocol commit](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/e23f8b66) and [Swimmer field selection](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/fa5e2fe2) precede the [published Swimmer test](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/257b2192). Commit order documents publication timing. It cannot exclude private inspection before publication.

The [Ant comparison panel](../../results/ant-sb3/language/judge/inputs.json) includes a [trip that ended immediately](../../results/ant-sb3/test/trips/0029-actor.json). Its initial observation has a recorded response even though no motor command was necessary. Ant's pair sampler uses all recorded observations within the test split. The transfer sampler uses the saved test grid.

The signed predictor receives directions from the discovery responses. Scoring every possible donor list within the same layer and basis tests the expected score after reassignment. The reassigned list still uses the receiving neuron's fitted directions. Empty lists earn half credit. This comparison tests the selection of names. A good score cannot establish the correctness of any written direction, a causal influence of the named input, or performance outside the sampled distribution. The separate [reader endpoint](../preregistration.md#h2--do-words-predict-activity) keeps its calibration requirement.

## What the recording grid can miss

The subset of interest is fixed by exact constancy on the sampled discovery responses. Each departure is a recorded value different from the discovery reference. A count of neuron and frame pairs can include many observations from one trip. A count of neuron and trip pairs counts a neuron at most once per trip. Neither counts independent training runs.

The comparison with random timing conditions on the full recording and preserves both endpoints. For each interior sample, [the hypergeometric probability](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html) of detecting any departure gives its contribution to the expected count. Selection guarantees that the discovery grid missed every departure in this subset. The [Hopper example](../../results/activity-sampling/hopper.json) illustrates a sampling limitation. Its timing alone cannot establish that the neuron controls movement.
