# Do the Ant recordings show a continued intervention after release?

**Verdict.** The films support claims about recorded motion immediately after release. They cannot establish that the edited unit remains active or that the unmodified controller actively corrects a joint. The [simulator loop](../../src/sustained/simulate.py) stops changing the neuron, then computes actions on the body state reached in each branch. The branch states differ at that point. A comparison with passive dynamics or a shared state intervention would be needed to separate feedback from momentum and contact.

## Timing and missing states

The [methods note](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/a436c0d2/docs/video-evidence.md#what-happens-after-release) was written before calculating these summaries and after viewing the original films. The lag, plot choices and narratives remain retrospective. This is separate from the [path](../ant-clamp-protocol.md) and [posture](../ant-posture-protocol.md) movement tests. The plots emphasize two contrasts selected after seeing the results. The [table](../experiments/film-release/experiment.md) retains every original test, including the failures.

The release pose already contains the effect of the last overwritten action. The next comparison must count ordinary decisions from that frame. [Tests](../../tests/test_film_release.py) use continuous yaw through a wrap, known forward and sideways motion, decreasing versus increasing signs, and stops before, on and after a comparison boundary. A stopped branch stays visible but contributes no additional measurements. The original posture trial that ends early [appears across multiple rows](../../results/film-release/audit.json). Those rows share the same reset and are dependent. The separate early arrival in a displayed random direction removes no orange or teal observation.

## Independent calculation

[Check the published numbers](../../scripts/check_release.py) with `uv run --frozen python scripts/check_release.py` after rebuilding the report. The checker reads the browser index, verifies the source archive hashes, uses the [original quaternion equations](../../src/sustained/design.py) for travel and turn, and reconstructs joint coordinates and capsule endpoints with [MuJoCo forward dynamics](https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-forward). It does not use the [snapshot extraction](../../src/publication/film_release.py) or infer measurements from projected image points. The [receipt](../../results/film-release/audit.json) records the worst error, every unavailable cell and the exact index digest. The physical signs in the new table deliberately differ from the direction-adjusted test scores for decreases.

[Browser checks](../../scripts/check_replay.py) exercise the filmed starts, multiple cameras, both groups of targets, a missing reading and the links on the standalone chart. The original [gallery test](../../tests/test_hold_gallery.py) also caught a partial-publication failure. A path-only report could try to interpret a hip measurement that did not exist. The explanatory sentence now requires both measurements.

## Inference limits

The gap change for each start is the later orange-minus-teal measurement minus that same difference at release. The [paired bootstrap](../../src/publication/film_release.py) resamples starts, preserving both instants in a draw. Repeated decisions and limbs do not increase the sample size. An identical observed change across all starts cannot yield useful variability by resampling. Pointwise intervals are descriptive. No new claims of statistical significance or direction-independent effects follow.

The selected leftward film shows a smaller signed displacement difference later even though the average grows. The hip example shows a change in relative order. These comparisons concern signed positions and joint angles. They cannot show a persistent velocity change, establish when either effect vanishes, or test whether the same behavior recurs after another training seed.

## Linked chart checks

The [plot](../../src/publication/release_plot.py) uses strict inequalities. For the hip, the orange-minus-teal angle goes from below zero to above zero. For lateral travel, the signed difference increases, even if the absolute separation shrinks. [Tests](../../tests/test_film_release.py) reconstruct both counts and compare every link with the original eligible reset numbers. Gold marks the previously selected examples. The first local browser check returned a missing chart because the local dashboard only serves named files. The [dashboard](../../scripts/dashboard.py) now serves the published SVG and the same relative links work on both hosts. [Chrome](../../scripts/check_replay.py) checks the response type and follows each gold point to the exact film start.
