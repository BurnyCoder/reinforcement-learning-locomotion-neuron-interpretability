# Review of MountainCar with Augmented Random Search

## Does the tiny actor reproduce the released policy?

I checked the [frozen source](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/tree/b073bb92555e8d2c32ab2b0f5e84c50789d76d63), [state dictionary handling](../../src/transfer/reference.py) and [instrumented actor](../../src/transfer/actor.py). The archived configuration uses a normalized input and a squashed motor command. The action includes the last scaling operation in single precision. The library comparison covers the original input normalization, hidden activations, raw output and executed action on every pilot decision.

The [pilot](../../results/transfer/car-ars/pilot/summary.json) had exact agreement and reached the flag on every start. Unchanged activation reinsertion and reapplying all recorded actions also passed. As a separate check, [offline reconstruction](../../results/transfer/car-ars/audit/pilot.json) reproduced the physical states, flag and effort cost from the [published equations](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121). Computing the output in double precision produced a small rounding difference within tolerance. No intact motor value exactly reached a bound.

Both paths start from the same archived observation moments. Both run in the current Python and PyTorch environment. Similar rewards to the [publisher's examples](https://huggingface.co/sb3/ars-MountainCarContinuous-v0/blob/b073bb92555e8d2c32ab2b0f5e84c50789d76d63/results.json) offer a plausibility check only. This pilot establishes suitability for paired controls. The role of a particular unit requires a separate intervention.

## What do the matched pilots tell us?

Both control arms used the same physical starts as the intact actor. The [control records](../../results/transfer/car-ars/controls/summary.json) show no arrivals and every run stopped at the cap. The [audit](../../results/transfer/car-ars/audit/controls.json) checks for zero commands in the first control, legal bounds in the second, the steps and the final outcome. The actor therefore cleared the behavioral qualification gate.

Every paired success contrast is identical. A [resampling distribution with no variation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) gives coincident endpoints under the registered percentile calculation. They describe the empirical sample. They cannot establish perfect reliability on future resets. The random and zero-action comparisons show that reaching the flag on these trials required useful commands. They do not compare this checkpoint with a hand-written momentum controller or other trained policies.
