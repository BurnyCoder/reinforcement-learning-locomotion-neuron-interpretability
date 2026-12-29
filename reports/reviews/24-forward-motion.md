# Reviewing the forward-motion measurements

## Before the Swimmer pilot

The [archived transfer configuration](../../configs/transfer.json) and [tensor metadata](../../results/sources/transfer.json) bind two forward-motion checkpoints. Both are already trained. Use [the existing transfer protocol](../transfer-protocol.md) and [natural splits](../runs.md). Speed can be high before a fall, so report both measured speed over completed decisions and the survival distribution. Neither body receives a destination. A change to its motor command would establish no claim about selecting a destination.

**Clock and observation order.** The [Swimmer source](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/swimmer_v3.py) drops the two world coordinates. The [checkpoint settings](https://huggingface.co/sb3/ppo-Swimmer-v3/blob/33f1057630e96cd29243427647653bf2179864f4/config.yml) and [time wrapper](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/common/wrappers/time_feature.py) require a remaining-time feature before normalization. At decision zero the fraction is one. At the final cap it is zero. Check all observations including the one following the last action. A time feature alone can predict periodic actions on similar trips. Separate it from evidence of direct motor control.

**Hopper boundaries.** The [original code](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/hopper_v3.py) uses strict inequalities for health. It clips observed velocities, yet the physical state determines termination. With termination on loss of health enabled, the last command receives the living bonus even if the body falls. This can be checked against the [Gymnasium implementation](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/hopper_v4.py).

**Counterexamples.** The [offline check](../../src/publication/transfer_audit.py) uses stored simulator states and actions to reconstruct the forward term, quadratic control penalty, bonus, stop flags and input order. [Tests](../../tests/test_forward_audit.py) change the countdown, swap rewards while keeping total return unchanged, cross a health boundary, remove the terminal bonus or leave a clipped input unbounded. The audit is independent of the simulator's reward and observation methods. It cannot verify the simulator's unknown original numerical build or training distribution.

## Swimmer pilot

The [pilot trace summary](../../results/transfer/swimmer/pilot/summary.json) records exact agreement with the published actor for every normalized input, hidden activation, raw output and bounded motor. The [state-based audit](../../results/transfer/swimmer/audit/pilot.json) also verified the clock, physical reward components, stop flags and ordering. The episode cap was reached in every replay. Many motor outputs are at their limits, so sensitivity of the raw output alone is insufficient evidence for steering. The paired passive and random controls are still unopened at this checkpoint.

## Paired Swimmer controls

The [paired comparisons](../../results/transfer/swimmer/controls/summary.json) favor PPO in mean forward speed against both passive and uniform random commands. The [command audit](../../results/transfer/swimmer/audit/controls.json) independently recovered the control observations and rewards and verified the stop flags. All arms ran to the same cap, so exposure length cannot explain this speed difference. This check supports proceeding to discovery. It does not show that a particular hidden unit controls speed or timing.

## Swimmer discovery and validation

All episodes lasted to the cap, with similar mean forward speeds in the [discovery](../../results/transfer/swimmer/discovery/summary.json) and [validation](../../results/transfer/swimmer/validation/summary.json) sets. The [state checks](../../results/transfer/swimmer/audit/validation.json) include the post-command observation at the cap. Every [native response](../../results/transfer/swimmer/rules/summary.json) varied in discovery. Each screened trip supplied an eligible pair of states. The [selected units](../../results/transfer/swimmer/edits/discovery/summary.json) maximized command projection within each layer in discovery. Their selected estimates can be optimistic. A transferred response could reflect remaining time or phase of the stroke instead of a particular joint. Use the independent test for performance, and keep physical movement and changes in motor commands distinct.

## Hopper pilot

The [untouched policy](../../results/transfer/hopper/pilot/summary.json) completed every pilot episode without a fall. It agreed exactly with the saved actor on normalized observations, activations, raw actions and bounded commands. The [state checks](../../results/transfer/hopper/audit/pilot.json) recovered the task rewards and stop conditions. The [archived evaluation](../controller-sources.md) gives similar returns. This agreement on healthy trajectories cannot test the living bonus on a terminal fall. The paired controls will supply a separate check if they fall. Swimmer language inference used a different process and separate files throughout.

## Paired Hopper controls

Both [control policies](../../results/transfer/hopper/controls/summary.json) fell on every reset. The original controller survived to the cap and had higher mean forward speed in both paired comparisons. The [state audit](../../results/transfer/hopper/audit/controls.json) now covers terminal falls including the final reward. Speed is averaged over each arm’s own lifetime. Different lifetimes and the living bonus mean that subtracting total returns would mix forward movement and survival. These are engineering checks on one trained controller. They cannot isolate the contribution of any one hidden response.

## Swimmer language inventory before testing

The initial disk-backed Qwen client recorded [machine samples](../../results/transfer/swimmer/resources/20261229T224031.874273Z.jsonl) but received no completed answer. After repeated transport timeouts it was stopped during the next request. I verified the local SSD copies of both models against the earlier model hashes, template digests and Ollama version. The [retried writer](../../results/transfer/swimmer/language/write/model.json) preserved the request settings and completed [the inventory](../../results/transfer/swimmer/language/frozen.json). The [separate reader](../../results/transfer/swimmer/language/reader.json) failed [validation](../../results/transfer/swimmer/language/calibrate/calibration.json). Recomputing the balanced signs at displayed precision reproduced every label. Correct instructions barely improved accuracy over omitting them. Even a positive held-out comparison cannot establish H2. The [transfer lock](../../results/transfer/swimmer/freeze.json) and separate [field lock](../../results/rule-fields/swimmer/freeze.json) both precede the held-out trips.
