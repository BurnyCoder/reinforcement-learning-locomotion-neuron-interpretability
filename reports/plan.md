# Neuron interpretability in locomotion agents, starting with Ant

The [release verification plan and findings](reviews/cpu-release.md) cover independent checks of the archived evidence, targeted CPU inference and corrections to the publications. The [original research plan](preregistration.md) and its experiment sequence remain unchanged.

The [independent CPU review](reviews/independent-review.md) checked the existing evidence and selected controller replays. The original research sequence below gives the intended order. See [progress](progress.md) for completed stages. The audit did not start the planned deeper MountainCar circuit experiment, resume language inference or retrain any checkpoint.

The [sustained Ant follow-up](ant-clamp-protocol.md) prioritizes a visible test of distinct single-unit effects with side-by-side video after the first MountainCar. Preserve the earlier one-step test and its negative outcome. Resume the remaining roster in the order below.

**Implementation update.** [Reference checks](../docs/reference.md) now precede discovery under [amendment 01](amendment-01.md). The corrected actor uses the source policy's PyTorch operations. Follow the [progress record](progress.md) and [generated results](summary.md) for what has actually been run.

The [transfer implementation](../docs/transfer.md) includes separate library versions, calibration, frozen discovery inputs and within-trip interventions. The [policy selector](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#transfer) uses archive metadata until the corresponding pilot has run. The held-out Ant steering result did not support a single-neuron steering label. Keep the primary analysis and all controls intact, including that negative result. [Circuit acceptance](preregistration.md#h4--can-a-smaller-circuit-reproduce-the-behavior) still requires fresh behavioral tests.

Can a simple rule predict when a neuron responds, and does changing that neuron steer the agent as predicted? Start with [GoalReachAnt](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip), a four-legged agent that receives the destination relative to its body position. Then test how well the method transfers to simpler agents.

## In scope

The [Hopper follow-up](hopper-hold-protocol.md) changes intervention timing and tests missing responses under the frozen PPO controller. It uses separate start streams and leaves the circuit split sealed.

The [transfer protocol](transfer-protocol.md) adds the paired observation rules, simulator checks and reset budgets for the later agents. It was specified during the Ant run, before transfer inference. The initial [Ant protocol](preregistration.md) stays unchanged.

- Start with Ant. Then study MountainCar, PointMass, Swimmer, Hopper and BipedalWalker in order of movement complexity. Together they cover variable destinations, fixed finishes and forward travel.

- Study neurons in the network that chooses the agent’s actions. Draw on [Goodfire’s neuron study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) and [companion essay](https://already-clean.goodfire.com/).

- Use existing networks trained by reinforcement learning alone. Keep the weights fixed. Fit explanations separately. Do not retrain the agents or use the maze planner.

- Run both language models locally first. Use the GPU where it helps. Any switch to a paid or hosted service requires a separate decision.

- **First, study individual neurons across all agents.** For every hidden neuron in each action network, fit a mathematical rule, generate a language model explanation and test the description with a separate language model. Perform causal interventions and compare with random controls. Preserve failures and neurons that stay constant.

- **Next, trace circuits in the simplest agents.** Identify how neurons work together to turn observations into actions. Replace parts of the network with interpretable rules and test what behavior survives.

- **Then attempt reconstruction for every agent.** Measure which actions and movement patterns the proposed rules reproduce, where they fail and what remains unexplained. Complete understanding is a research goal, not an assumed outcome.

## The first experiment

**Change the goal from the same starting pose.** Place two targets five units away, 90° apart. Record each neuron’s response to both targets. Then keep the original destination and copy just one neuron’s value from the alternate run for a single decision. Compare where the ant moves over the next five decisions. The alternate run supplies the value, so we call it the donor.

| What we want to know | Evidence to collect | What would weaken the claim |
| --- | --- | --- |
| Are the network’s own neurons easier to explain? | Compare short rules fitted to each neuron with equally short rules fitted to random mixtures of the same layer. | Both predict new episodes equally well, or the mixtures do better. |
| Can another model use the explanation? | Give a second model just the description and fresh paired observations. Score its predictions against recorded activity. | Shuffling descriptions gives similar accuracy, or the reader fails known rules. |
| Does the neuron influence steering? | Measure how far the agent shifts toward the alternative goal after the swap. | An equally large random change does as much, or only the motor signal changes. |
| Can the explanation replace computation? | Run the agent using simplified rules. Test both destination success and responses to interventions. | The rules imitate normal actions but fail during a new turn or a disturbance. |

**Which Ant?** Use the [released controller](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip) and its [training configuration](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L27-L52). The network reads 27 body measurements and two goal offsets. Four layers of 256 hidden neurons drive eight motors. The [environment](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L90-L154) replaces the target on arrival. Score the first visit within 0.20 units of the original target before that switch.

**Limits.** This is one trained Ant. We can test effects of changing its neurons in simulation. Differences between bodies, algorithms or checkpoints alone cannot show what caused their networks to differ. The plan was written before measurement. The [generated results](summary.md) distinguish pilot, discovery and held-out comparisons.

**Primary comparison.** Fit a separate depth-three decision tree to each varying neuron and each coordinate in 32 random rotations per layer. Compare prediction errors on 256 new episodes. Report a paired 95% interval. A lower bound above zero for the native advantage supports simpler prediction. Test steering separately on 128 new starts in both directions. The [measured comparison](summary.md#h1--individual-neurons-versus-rotations) and [intervention results](summary.md#h3--paired-intervention-test) retain the original budgets.

## Local language models

The [calibration audit](../docs/protocol.md#reader-verification) reconstructs the reader inputs without accessing the held-out test. It checks which side is correct from the numbers actually printed. Report left-side preferences in all three conditions since guessing a fixed position scores at chance on the balanced examples. These diagnostics preserve the original calibration gates. For the [time estimate](progress.md), use the observed median calibration request until real evaluation batches are available, then use measured cost per completed target, including optional comparisons.

**Qwen 3.5 has priority.** Use local Qwen 3.5 first to explain every neuron and matched random direction. Save its predictions, counterexamples and descriptions before independent evaluation. Local Gemma 4 receives the frozen descriptions and unseen observation pairs. It cannot see Qwen’s examples, activation values or the correct answers.

**Local models.** Run [Qwen 3.5 4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf) and then [Gemma 4 E2B Instruct](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/blob/main/gemma-4-E2B_q4_0-it.gguf) locally, one at a time. Both ran on the 8 GB GPU. [Calibration failed](../results/ant-sb3/audit/calibration.json), including the [separate single-pair diagnostic](experiments/ant/reader-diagnostic.md). Report the Ant language evidence as inconclusive and keep the mathematical and causal tests independent.

## How to inspect the evidence

Each steering clip links to the [observations used for its language explanation](../docs/writer-evidence.md). Treat responses measured on these examples, measures on held-out trips and effects of forcing a response as separate evidence. For [Hopper and Ant](../docs/activity-sampling.md), inspect the unsampled frames before interpreting an apparently constant response. The retrospective comparison of sampling times does not change the original test roster.

The [PointMass follow-up](point-hold-protocol.md) asks whether separate hidden responses can move the body in different physical directions near a single fixed target. Its dedicated starts and new control arms keep this question separate from the paired velocity swaps. The [design review](reviews/22-point-holds.md) describes the possible role of settling and of activation changes outside the observed range.

The [sustained Ant movies](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#films) compare the original walk with a random direction and a single held response. The [supplementary protocol](ant-clamp-protocol.md) specifies how we selected these effects. They do not replace the earlier goal-swap test. The [additional MountainCar evaluation](car-hold-protocol.md) asks whether repeated suppression has a larger effect on arrival time than sustained controls. The [recorded climb and paired delays](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#car-movie) show how the chosen example compares with the others.

The [interactive explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#inventory) lets readers select any Ant neuron, inspect its rule and written explanation, then compare the original motion with a neuron swap and a random control from the same state for the preselected candidates. The [blind comparison view](experiments/ant/reader-display.md) links the questions to the graded answers after verification. Keep immediate action, movement and eventual success separate.

Keep the live progress dashboard and full inference logs local. Use the same saved results for the public GitHub Pages explorer, README figures, paper and experiment reports. Include unsuccessful tests and link every reported score to the underlying data and analysis.

See the [prospective protocol](preregistration.md) and [implementation sequence](runs.md).

The [additional Ant films](ant-posture-protocol.md) extend the earlier movement screen with new start streams, posture measurements, activation-range checks and an explicitly adverse test. Retain all earlier movies, controls and negative outcomes. Continue the [PointMass direction study](point-hold-protocol.md) separately.

The [additional field comparison](field-protocol.md) separates the observation names in Qwen’s rules from the independent reader’s use of language. Commit the diagnostic before Swimmer writing, lock each new set of field choices and covariance signs before opening its test and label analyses of earlier checkpoints retrospective. Keep all original calibration failures and H2 decisions.

The [replay viewer](../docs/replay.md) is a retrospective way to inspect every start in both Ant movement studies. It keeps trial selection and inference separate. The [first-hit chart](../docs/video-evidence.md#time-to-goal) keeps misses in the denominator. The [geometric check](reviews/31-ant-replay.md) compares the exported frames with the recorded joint angles, including cases with a sign opposite to the one in a film. No additional policy trials or changes to the planned criteria are involved.

The [matched target intervention](foot-goal-protocol.md) asks why the sign of the filmed foot effect can vary. Hold the starting pose fixed within each target comparison, include both warm-up directions and retain the original set of controls. This supplement uses new resets and leaves the circuit starts untouched.

The [completed comparison](experiments/foot-goal/experiment.md) supports a target-dependent gait response. Keep the original ranking based on the original tests. A follow-up question concerns body orientation and the other legs. Treat relative height as a post hoc description.

Begin the [first circuit study](ars-circuit-protocol.md) with the shallow ARS car. Intervene on exact connections, fit restricted rules on unmodified discovery trips, select a single smaller controller on validation and publish its identity before the reserved resets. Require preservation of the intervention signs in addition to motor accuracy and arrival. Keep the indirect controls and the direct tree separate. [Review](reviews/37-ars-circuit.md) · [Run order](runs.md#first-circuit-comparison)

The [shallow circuit comparison](experiments/ars-circuit/experiment.md) completed with a substantially exaggerated suppression effect in the smaller controller. The [independent review](reviews/37-ars-circuit.md) limits the claim to the prespecified margins and directions. For the PPO car, an intervening layer allows a different question about changing one connection, restoring a receiver and observing whether the earlier causal effect survives. Keep the original stages and all prior negative results.

The [post-release comparison](experiments/film-release/experiment.md) describes the original Ant videos using the states directly after the hold and a quarter-second later. This presentation step uses no new policy runs and does not change the remaining reconstruction stages. [Timing and inference limits](reviews/38-ant-release.md).
