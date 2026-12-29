# Review of MountainCar with PPO

## Identity and calibration of the simulator

The [archived policy](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0/tree/2111a66bf69db028cd2db582aa004d58a735effd) and [input statistics](../../configs/transfer.json) stay fixed. Its [deterministic actor](../../src/transfer/actor.py) applies hyperbolic tangents in the hidden layers and clips the action mean. The [ARS policy](16-car-ars.md) has a single rectified layer and passes the raw output through a hyperbolic tangent. These controllers also differ in their weights, training, normalization and trajectories. Comparing them cannot isolate the effect of depth, activation choice or learning algorithm.

The [intact pilot](../../results/transfer/car-ppo/pilot/summary.json) reproduced the library at every recorded hidden and motor value. [Independent recomputation](../../results/transfer/car-ppo/audit/pilot.json) also agreed on the bounded commands, [dynamics and flag](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121). The policy reached the flag on every pilot start. Some outputs hit the command limits exactly. Report the executed command as well as pre-clipping sensitivity. This check supports proceeding to paired controls. It cannot establish that any particular neuron causes movement.

## Do the intact and control trips differ?

Under the same pilot resets, neither zero nor uniform actions reached the flag. All control trips ended at the time cap. The [control records](../../results/transfer/car-ppo/controls/summary.json) and [trajectory audit](../../results/transfer/car-ppo/audit/controls.json) support the behavioral qualification gate. These are deliberately simple controls against action-independent success. Neither tests optimality or separates the effects of normalization from the learned weights.
