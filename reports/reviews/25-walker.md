# BipedalWalker measurement checks

## Before the first policy replay

The [published PPO model](https://huggingface.co/sb3/ppo-BipedalWalker-v3), [pinned archive inventory](../../results/sources/transfer.json) and [input wrapper](../../src/transfer/tasks.py) define this experiment. [Gym 0.21.0](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py#L401-L457) is the source for the velocity scale, action cost, terminal reward and observation order. The [registry](https://github.com/openai/gym/blob/v0.21.0/gym/envs/__init__.py) sets the cap. The [current environment guide](https://gymnasium.farama.org/environments/box2d/bipedal_walker/) describes the task at a higher level. We use the release-era code for replay.

**What would invalidate an apparent success?** A fall can end a trial after a large forward displacement. A high return can coexist with a timeout. We count a finish only after crossing the boundary strictly and without a fall. The last fall reward replaces the shaping increment and effort cost. The previous shaping term already exists at reset because reset returns the result of an internal step. A displaced reward stream could sum to the correct return and still be inconsistent with the motions.

The [independent check](../../src/publication/transfer_audit.py) recomputes each reward from changes in horizontal position and absolute torso tilt plus the cost of the bounded commands. It reconstructs both velocity channels using the stored physical velocities, checks the range of the lidar readings and requires binary foot contact indicators. It tests the final observation even after a fall. [Adversarial tests](../../tests/test_walker_audit.py) exchange rewards while preserving their total, change an action or observation, cross the finish by one representable step, and combine a terminal fall with crossing the finish.

**Limits.** Hull collisions cannot be reconstructed independently from the recorded positions alone. The terminal reward check is conditional on the archived fall signal. Valid contact indicators and lidar fractions do not prove that the correct leg or terrain produced them. The [prefix replay](../../src/transfer/rollout.py) and [fresh Box2D world](../../src/transfer/tasks.py) provide a complementary check of the underlying trajectories. In causal comparisons, the saved horizontal coordinates describe the centers of the lower leg bodies, so a change can occur in the air as well as at contact. Treat foot contact and leg position as different outcomes. The reader and the [later circuit test](../preregistration.md) remain separate.

## BipedalWalker pilot

Every [intact pilot](../../results/transfer/walker/pilot/summary.json) crossed the finish without a fall or timeout. The library comparison was exact on these observations for scaled inputs, hidden responses, unbounded commands and bounded commands. The [separate audit](../../results/transfer/walker/audit/pilot.json) recovered the rewards and end conditions. Some commands reached the legal bounds. Comparing only the bounded actions could have hidden differences before clipping. Agreement here qualifies this adapter for a paired control test. It tells us nothing yet about the role of any neuron.

## Matched pilot controls

Neither [control](../../results/transfer/walker/controls/summary.json) finished on any of the same terrain resets. The passive body moved forward briefly and fell every time. The random controller sometimes reached the cap. A positive mean speed under either control is compatible with a failure to finish. The [audit](../../results/transfer/walker/audit/controls.json) reconciled the stops and the rewards. The observed paired finish contrast is constant across these resets. A bootstrap interval with equal endpoints reflects that sample and provides no bound against unseen terrain failures.

## BipedalWalker discovery and validation

The perfect pilot did not extend to every terrain. The [discovery audit](../../results/transfer/walker/audit/discovery.json) and [validation audit](../../results/transfer/walker/audit/validation.json) each found a fall. The original denominators include them. I checked the [discovery](../../results/transfer/walker/discovery/archive.json) and [validation](../../results/transfer/walker/validation/archive.json) archives against both publishers and verified each episode on the downloaded Hub copies. Every hidden coordinate varied in the [discovery sample](../../results/transfer/walker/rules/summary.json). The [candidate screen](../../results/transfer/walker/edits/discovery/summary.json) matched an early pair on every planned discovery reset. A contact change between states is required by design. Differences in joint velocities and terrain may also contribute to the command. Even a successful intervention would not show isolated contact sensing or establish a role late in the walk.

## Walker inventory before test

The [full inventory](../../results/transfer/walker/language/frozen.json) has one local Qwen description per unit or rotation direction. The [calibration record](../../results/transfer/walker/language/calibrate/calibration.json) failed the frozen reader requirement. I recomputed choices from the submitted arrays. The exact rule scored slightly below omission, and reversing its sign changed very few choices. Gemma frequently alternated answer position. Keep the held-out accuracy comparison as a diagnostic even if its interval excludes zero. The [pretest lock](../../results/transfer/walker/freeze.json) was created before held-out trips, edits, reader decisions or scores existed. No circuit starts were used.

## Held-out walking and blind reading

One terrain ended with a fall in the [new test](../../results/transfer/walker/audit/test.json). I kept it and verified every bounded motor command. The archived trials are complete. I checked the [episode bundle](../../results/transfer/walker/test/archive.json) on both hosts and verified every file after a fresh download. A single trained policy and the built-in terrain distribution limit generalization. A perfect small pilot was compatible with occasional failures on every larger split.

The [independent language replay](../../results/transfer/walker/audit/reader.json) reproduced the native, rotated and difference estimates on the held-out pairs. The [full score record](../../results/transfer/walker/language/summary.json) shows considerable reuse of the same answer pattern. Assigned descriptions did slightly worse than shuffling them for native coordinates. Both the native interval and the native versus rotation interval include zero. The [calibration failure](../../results/transfer/walker/language/calibrate/calibration.json) would preclude a positive conclusion even with a larger measured difference. The sample does not establish that the text is uninformative.

## Causal effects

The [motion review](28-transfer-motion.md#walker-transfers-and-recovery) separates the first action, subsequent lower-leg displacement and eventual task performance. Both candidates changed the next command in the predicted direction compared with matched peers and random directions. The physical sign of a leg offset does not describe the direction of each individual step. These outcomes use the frozen actuator and archived terrain starts. The [full comparison](36-controller-comparison.md) also distinguishes relative and absolute rule skill.

## Tree skill and alternative predictors

I checked all completed [predictor scores](../../results/transfer/walker/score/summary.json) before comparing controllers. The paired depth-three difference favors neurons. The shallower and deeper trees and restricted symbolic family have the same ordering. The linear score exceeds both depth-three scores and ties across bases to the displayed precision. This is evidence about the simplicity of a representation under a particular predictor family, with uncertainty across resets in one checkpoint. It does not show that mixing erases information, that trees are the best predictor or that the verbal descriptions explain motion.
