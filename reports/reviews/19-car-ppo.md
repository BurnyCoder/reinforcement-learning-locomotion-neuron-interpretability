# Review of MountainCar with PPO

## Identity and calibration of the simulator

The [archived policy](https://huggingface.co/sb3/ppo-MountainCarContinuous-v0/tree/2111a66bf69db028cd2db582aa004d58a735effd) and [input statistics](../../configs/transfer.json) stay fixed. Its [deterministic actor](../../src/transfer/actor.py) applies hyperbolic tangents in the hidden layers and clips the action mean. The [ARS policy](16-car-ars.md) has a single rectified layer and passes the raw output through a hyperbolic tangent. These controllers also differ in their weights, training, normalization and trajectories. Comparing them cannot isolate the effect of depth, activation choice or learning algorithm.

The [intact pilot](../../results/transfer/car-ppo/pilot/summary.json) reproduced the library at every recorded hidden and motor value. [Independent recomputation](../../results/transfer/car-ppo/audit/pilot.json) also agreed on the bounded commands, [dynamics and flag](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L121). The policy reached the flag on every pilot start. Some outputs hit the command limits exactly. Report the executed command as well as pre-clipping sensitivity. This check supports proceeding to paired controls. It cannot establish that any particular neuron causes movement.

## Do the intact and control trips differ?

Under the same pilot resets, neither zero nor uniform actions reached the flag. All control trips ended at the time cap. The [control records](../../results/transfer/car-ppo/controls/summary.json) and [trajectory audit](../../results/transfer/car-ppo/audit/controls.json) support the behavioral qualification gate. These are deliberately simple controls against action-independent success. Neither tests optimality or separates the effects of normalization from the learned weights.

## Discovery before language inference

The [discovery trips](../../results/transfer/car-ppo/discovery/summary.json) and [validation trips](../../results/transfer/car-ppo/validation/summary.json) all reached the flag. All responses varied in discovery. [Matched visits](../../results/transfer/car-ppo/edits/discovery/summary.json) were available on every scheduled discovery start. The candidates maximize the directional command change in their own layers. A positive estimate in a selection sample is expected even with many weak effects. Do not treat those discovery means as independent evidence of a successful swap.

A Windows progress-file replacement stopped one discovery process. The original task resumed using its validated start files. The [offline replay](../../results/transfer/car-ppo/audit/discovery.json) includes the complete set of starts. A [Windows-only wrapper](../../scripts/windows_transfer.py) now retries a brief permission failure on the progress indicator. It runs the unmodified study entry point and uses the original writer for all measurement and freeze files. The [reader overlap test](../../tests/test_status_read.py) covers interference with the status file and propagation of errors on other paths.

## Before the test

The [calibration record](../../results/transfer/car-ppo/language/calibrate/calibration.json) failed the preregistered checks. Independent arithmetic using the displayed precision recovered every validation label and the reported reader accuracies. Reversing the rule rarely changed an answer. Removing the rule exceeded the correct rule on this sample. The locked test can describe the reader's predictions but cannot establish or rule out useful explanations.

The [separate ordering diagnostic](../experiments/car-ppo/direction.md) makes some of Qwen’s unambiguous statements directly testable. It uses only one field with a restrictive syntax. This choice was informed by reading some examples and the validation failure. It can miss relevant claims and the accepted panel need not be representative. The selection uses no test outcomes. Results of the full language procedure, including verbose outputs, remain primary for this transfer question.
