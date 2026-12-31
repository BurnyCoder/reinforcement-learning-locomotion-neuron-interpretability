# What can a single neuron tell us about locomotion?

**Follow-up on visible motion.** [Li et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf) used neural and physical time series to identify units and overwrite activations in control policies. Some of their behaviors involve groups of units. [Rush et al., 2024](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full) sustained ablation during a simulated quadruped’s response to perturbation. Their recurrent policy differs from the feedforward goal-reaching Ant. Our [single-unit experiment](ant-clamp-protocol.md) separates immediate interventions, movement through several strides, and eventual recovery from the edited state.

A four-legged agent can move toward a target while many of its neurons follow the rhythm of its gait. A neuron that responds more on leftward trips might simply respond to the stance of a particular leg. The study asks whether a short physical rule predicts that response on new trips, then whether changing the response shifts the animal toward the alternative goal.

This is a focused review for the experimental design. The findings below belong to the cited authors. The [comparison of existing approaches](state-of-the-art-review.md) and [methods review](standardized-methods-review.md) explain the proposed tests and their limits.

For the implemented study, compare the [tree settings](standardized-methods-review.md#h1--physical-rules-at-a-fixed-complexity) with the original HalfCheetah regressors. The [independent review](reviews/independent-review.md) separates the evidence from the released controllers from findings in other environments.

## Extension to fixed goals and forward movement

This section was added after Ant data collection began and before transfer policy evaluation. [Jiang et al., sections 3 and 4](https://arxiv.org/pdf/2502.00684) fitted logical expressions to thresholded neuron responses using value-guided partitions of the observed state. In their LunarLander example, editing an input changed both a named response and the selected action. This motivates reading combinations of physical measurements. An input change can affect several internal routes. To measure a particular unit's influence, we also hold the recipient's inputs fixed while transferring that unit alone. The outcome of interest may be a change in a continuous force with no change in arrival.

[Bastani, Pu and Solar-Lezama](https://people.csail.mit.edu/asolar/papers/BastaniPS18.pdf) extracted policies using an expert value function and repeated data collection by the learner. Their verification arguments depend on the task dynamics and on the extracted controller. A direct regression fit to saved actions lacks those guarantees. Our [planned reconstruction](preregistration.md#h4--can-a-smaller-circuit-reproduce-the-behavior) separately measures error on shared observations, performance under the replacement's own state distribution and responses to intervention. We do not give the substitutes access to an expert critic.

## What counts as an explanation?

[Cammarata’s Goodfire essay](https://already-clean.goodfire.com/) proposes studying a network’s own neurons and the signals they pass to one another. It treats apparently unrelated examples as a reason to look for a common computation. That working hypothesis suggests looking for rules that unify several poses or movement phases, while leaving room for multiple functions or unexplained activity.

[Tigges et al.](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) test distinct claims about a language model. They remove weak activations, trace upstream and downstream interactions, test descriptions on new text, and substitute simulated activations. Their random-direction comparisons in Figures 19–21 ask how much function a small set of directions preserves and how specifically those directions connect to other units.

GoalReachAnt uses a different computation. Its [training script](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L22-L54) specifies rectified linear units (ReLUs). A ReLU outputs zero for any negative input. Goodfire’s signed activations, expert routing and activation thresholds therefore cannot simply be transferred to this controller. Quiet states can tie exactly. Single-step commands also change which observations the policy sees next.

## Evidence from control policies

| Study | What the authors tested | Consequence for this study |
| --- | --- | --- |
| [Wang et al., CoRL, Figure 3 and Appendix E.2](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf) | They fit shallow regression trees from physical state to individual responses in compact HalfCheetah controllers. Their examples relate activity to gait and early touchdown. | Compare equally short rules for the actor’s own coordinates and random mixtures. A tree can predict a correlated variable without identifying its role in control. |
| [Rush et al., sections 3.4–3.6](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full) | They held selected signals at their normal walking averages and measured recovery from a sideways disturbance. Gradient-based ablation of units after the recurrent layer reduced recovery more than random ablation. The ordering reversed for units before that layer. | Use actual movement after an intervention, compare matched controls, and keep early motor output separate from recovery. Their question concerned balance in a recurrent controller. |
| [Obaru, Unitree G1 study](https://doi.org/10.3389/frobt.2026.1957291) | Across independently trained humanoid controllers, disabling particular joint outputs affected balance. The study explicitly limits the screen to the output layer. | Removing an actuator command has an anatomical interpretation. A hidden neuron can affect several commands. Repeated starts with one Ant cannot estimate variation across trained policies. |
| [Acero and Li, sections III–IV](https://arxiv.org/html/2403.14328v1) | They trained interpretable substitutes to imitate locomotion commands. Symbolic policies deteriorated as expert assistance declined, while the boosting models sustained locomotion in their tests. | Test a replacement both on saved observations and while it controls its own trajectory. Compare direct action imitation with replacing proposed internal computations. |

## What a successful intervention would mean

[Zhang and Nanda](https://arxiv.org/pdf/2309.16042) showed that intervention design and scoring can change localization conclusions in language models. [Makelov et al., section 3](https://arxiv.org/pdf/2311.17030#page=8) give a construction where replacing a projection recruits a normally dormant pathway. A change in the expected direction can thus occur even when the proposed explanation of ordinary computation is wrong.

For Ant, the useful comparison starts from the same body state under two possible goals. Copy one activation for one decision, keep the original goal, and observe whether the shift points toward the donor side. A valid scalar from a second run can still produce an unusual combination of hidden values. A failed replay, a fall, and a selective displacement each require different interpretations.

[Geiger et al.](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf) test a proposed correspondence between internal components by asking whether parallel interventions give corresponding outcomes. For a simplified locomotion circuit, this motivates checking whether the same internal change still alters motion as predicted. Agreement on ordinary trips alone supports behavioral fidelity on those trips. It leaves the internal mechanism open.

## Ant posture and leg motion

[Li et al., equation 5](https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf#page=6) hold selected hidden-unit activations constant over multiple decisions. The [QDAC examples](https://adaptive-intelligent-robotics.github.io/QDAC/) characterize Ant policies by foot contact. Our [follow-up](ant-posture-protocol.md) intervenes on one fixed actor and measures the resulting pose and trajectory, including failures. It does not optimize the controller for those behaviors.

## What can be learned when a reader fails calibration?

[Oikarinen et al.](https://proceedings.mlr.press/v267/oikarinen25a.html) report that some explanation metrics are insensitive to changing labels. [Goodfire](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) evaluates whether a description lets a judge predict responses. Our [narrower diagnostic](field-protocol.md) keeps the named variables alone and fits a direction on discovery. It tests a different claim and leaves the original reader results intact.

## Does a stimulation effect depend on the target?

[Li et al.](https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf) manipulate hidden units in a learned policy to influence movement. A change in one pose and target context leaves open whether the same manipulation does the same thing elsewhere. The [full-circle Ant recordings](../docs/replay.md) vary the pose and the requested direction together. Replaying a second target from each identical pose makes the two effects separable.

## From a movement to a replaceable circuit

[Acero and Li](https://arxiv.org/html/2403.14328v1) study distilling learned locomotion policies into boosted trees and symbolic functions. [Programmatically Interpretable Reinforcement Learning](https://proceedings.mlr.press/v80/verma18a/verma18a.pdf) searches a program space with a neural guide. [VIPER](https://papers.nips.cc/paper/7516-verifiable-reinforcement-learning-via-policy-extraction.pdf) uses action values to prioritize mistakes in tree extraction. These address the behavior of an alternative controller. They motivate comparing a direct action predictor with a reconstruction of named internal quantities. We have no consistent action-value oracle across checkpoints, so we use the same recorded inputs and equal weight for each trip.

[Geiger et al.](https://papers.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf) test a proposed relationship between two computations by interchanging internal states. Our narrower question is whether replacing a hidden calculation preserves the direction of a particular intervention. Matching task success alone would leave that question open. We report ordinary inputs and intervention results separately. Even agreement on these comparisons would leave other alignments and other interventions untested.

[Hein et al.](https://arxiv.org/pdf/1712.04170) already include a mountain-car benchmark in their work on programmatic control. Their hill, objective and controller search are distinct from imitating the specific [released ARS policy](https://huggingface.co/sb3/ars-MountainCarContinuous-v0). Their results do not set a numerical comparison for this actor. A short successful climbing rule is an established goal. Our additional constraint is to preserve a witnessed effect of changing one hidden response.

[Automated circuit discovery](https://arxiv.org/abs/2304.14997) examines contributions along selected connections. [Zhang and Nanda](https://arxiv.org/abs/2309.16042) show that the measurement and the perturbation matter in activation patching. We inspect all edges in a shallow feedforward controller and report both the unbounded sum and the bounded command. Its small size allows direct replay and algebraic checks, without a gradient approximation or a greedy search over edges.
