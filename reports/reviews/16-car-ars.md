# Review of MountainCar with Augmented Random Search

## Does the tiny actor reproduce the released policy?

I checked the [frozen source](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/tree/b073bb92555e8d2c32ab2b0f5e84c50789d76d63), [state dictionary handling](../../src/transfer/reference.py) and [instrumented actor](../../src/transfer/actor.py). The archived configuration uses a normalized input and a squashed motor command. The action includes the last scaling operation in single precision. The library comparison covers the original input normalization, hidden activations, raw output and executed action on every pilot decision.

The [pilot](../../results/transfer/car-ars/pilot/summary.json) had exact agreement and reached the flag on every start. Unchanged activation reinsertion and reapplying all recorded actions also passed. As a separate check, [offline reconstruction](../../results/transfer/car-ars/audit/pilot.json) reproduced the physical states, flag and effort cost from the [published equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121). Computing the output in double precision produced a small rounding difference within tolerance. No intact motor value exactly reached a bound.

Both paths start from the same archived observation moments. Both run in the current Python and PyTorch environment. Similar rewards to the [publisher's examples](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/blob/b073bb92555e8d2c32ab2b0f5e84c50789d76d63/results.json) offer a plausibility check only. This pilot establishes suitability for paired controls. The role of a particular unit requires a separate intervention.

## What do the matched pilots tell us?

Both control arms used the same physical starts as the intact actor. The [control records](../../results/transfer/car-ars/controls/summary.json) show no arrivals and every run stopped at the cap. The [audit](../../results/transfer/car-ars/audit/controls.json) checks for zero commands in the first control, legal bounds in the second, the steps and the final outcome. The actor therefore cleared the behavioral qualification gate.

Every paired success contrast is identical. A [resampling distribution with no variation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) gives coincident endpoints under the registered percentile calculation. They describe the empirical sample. They cannot establish perfect reliability on future resets. The random and zero-action comparisons show that reaching the flag on these trials required useful commands. They do not compare this checkpoint with a hand-written momentum controller or other trained policies.

## Discovery and selection

The [discovery](../../results/transfer/car-ars/audit/discovery.json) and [validation](../../results/transfer/car-ars/audit/validation.json) audits verified every recorded step. All responses varied on the discovery sample. The [fit checks](../../results/transfer/car-ars/rules/summary.json) cover the signed coordinate change, inverse and reproduced actions. Each [paired start](../../results/transfer/car-ars/edits/discovery/summary.json) supplied visits with opposite velocities near the same position. The selected unit had the largest positive donor-directed projection in the screen. This selection favors large estimated effects. Only the test can estimate the effect on new episodes. Random directions sometimes move coordinates outside observed ranges, so the scalar comparison with matched peers matters separately.

The report now includes a supplementary [exact interval](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) for the marginal success probability of each arm under independently sampled starts. I added it after seeing the degenerate pilot bootstrap. These intervals share starts across arms and should never be subtracted as if the arms were independent. They leave the registered paired contrast and gate unchanged.

## Where can the written explanation fail?

I found both an apparent sign reversal and a plausible sign rule while reading the writer’s evidence. The [manual interpretation](../experiments/car-ars/direction.md) fixes the eligible cases and directions before the test split opens. It is an exploratory diagnostic. The [registered reader](../transfer-protocol.md#numerical-and-language-comparisons) remains the basis for the formal language comparison.

## Calibration and freeze

The [calibration](../../results/transfer/car-ars/language/calibrate/calibration.json) failed the known-rule accuracy and reversed-instruction separation thresholds. I recomputed the comparison for each validation pair on the rounded position or velocity actually shown to Gemma. Every assignment matched the key. Responses changed on some reversals, but the improvement from correct instructions was small. The no-description accuracy was near chance. All predictions were parseable. The [manifest](../../results/transfer/car-ars/freeze.json) was created after successful offline replay of writer and calibration messages, before the test folder existed. Language results from this reader will remain inconclusive. The numerical and causal analyses use their own evidence.
