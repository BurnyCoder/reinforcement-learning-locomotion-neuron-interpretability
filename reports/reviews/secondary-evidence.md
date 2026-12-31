# Ant sensitivity and sparse language checks

The [independent calculation](../../scripts/recheck_secondary.py) reproduced the [alternative rule scores](../../results/ant-sb3/secondary/summary.json), their intervals and the [reported sparse accuracy](../../results/ant-sb3/language/summary.json). Run `uv run --frozen python scripts/recheck_secondary.py` to recreate the [comparison and coverage record](../../results/cpu-release/secondary.json) from the frozen files.

## Sparse language panel

The [reader procedure](../../src/locomotion/language.py) defines sparse activity by how often a response exceeds its own minimum in the [discovery sample](../../results/ant-sb3/discovery/sample.npz). This uses the fraction of sampled rows. The primary numerical rules instead weight trips equally. A quiet response here means equality to that measured minimum.

The checker rebuilt eligibility, sampled distinct resets within each target and reconstructed the answer key from the [full test records](../../results/ant-sb3/test/trips/). It compared every selected pair and label with the [saved choices](../../results/ant-sb3/language/judge/). The [coverage record](../../results/cpu-release/secondary.json) lists eligible targets with empty panels. Those targets have no pair to score. No rotated target qualified.

The published score averages target accuracies equally. Pooling pairs would give more weight to targets with more available comparisons. Both summaries are close to half. This diagnostic uses activity to choose pairs, unlike the [common test](../preregistration.md#h2--do-words-predict-activity). It cannot overcome the [failed reader calibration](../../results/ant-sb3/language/calibrate/calibration.json).

## Rule comparisons

The checker used [saved per-trip losses and coefficients](../../results/ant-sb3/secondary/) and [held-out observations](../../results/ant-sb3/test/sample.npz). It reconstructed standardized target energy, native linear and symbolic residuals, and discovery frequency mismatches for the random rectified features. It checked the overlapping depth-three losses against the [primary archive](../../results/ant-sb3/rules/comparison.npz). It did not refit trees or repeat selection.

Each bootstrap draw resampled trips and comparison banks separately using [multinomial counts](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.multinomial.html). Rotations share a layer's total squared energy. Random rectified features use their own energy denominators. The [results](../../results/cpu-release/secondary.json) show a positive tree advantage over rotations, essentially zero difference for unrestricted linear fits, and a negative first-layer comparison against random rectified features. The nonlinear prediction advantage depends on the comparator. These observations cannot establish that reinforcement learning created it.
