# Prospective protocol for the Ant neuron study

Frozen before any model run on 2026-12-29. See the [run matrix](runs.md) for the other six policies. Only H1 for the Ant is primary. Engineering settings, sample sizes and margins are study choices. Results will be recorded separately and any later amendments will retain the original protocol.

## The first question

Can equally short physical rules predict the network’s own neurons more accurately than random mixtures of those neurons? Test this first. Whether a neuron changes movement and whether an explanation can replace it are separate questions.

### Which computation is under study?

Use [Farama’s archived weights](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip), the [Soft Actor-Critic training script](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L22-L54) and the [goal environment](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L85-L154). Inspect metadata before loading. Pin the source revision, file digest, simulator, policy library and action mode. The saved model reports 18 million steps of a planned 30 million and training seed 42. Check those fields again before use.

| Part | What to record |
| --- | --- |
| Observation | 27 body variables and the two components of target minus current position in world coordinates. No maze planner. |
| Actor | Four fully connected layers of 256 units. Record the value after each rectified linear unit, which sets negative inputs to zero. This yields 1,024 neurons. |
| Output | Record the eight action means before output squashing and the actual bounded motor commands. Use deterministic actions for the main tests. Keep the critic and exploratory action noise outside the neuron count. |
| Simulator | Record body position, joint state, contacts, goal, time, reward components, falls and first arrival. Auxiliary outcomes such as contacts stay outside the primary rule inputs unless the policy itself observes them. |

**Arrival.** Save the original goal before stepping. Stop scoring that trial at the first state within 0.20 simulator units, or after 1,000 decisions. Record starts already inside as time zero and report their count. The environment can replace the goal immediately. Its default radius and the drawn marker differ from the training setting. Never rely on the returned goal, reward, or episode termination alone.

**Replay checks.** Match the saved model’s original deterministic actions within 0.000001 on fixed observations. Restore the [MuJoCo integration state](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#state-and-control), target placement, random number states, time limits and wrapper settings. On the same build require identical no-change replays or diagnose drift before testing interventions. A full hidden-layer swap must reproduce the donor’s next action to the same numerical tolerance.

## Data and separation

One reset means a new draw of starting conditions. Keep all frames, target variants, branch replays and edited versions of that start in one split. No frame or sibling trajectory crosses splits. Record independent random streams for resets, goals, rotations, examples, controls and interval estimates.

| Split | Independent starts | What may use it |
| --- | ---: | --- |
| Engineering pilot | 32 | Check replay, throughput, memory, agent competence and logging. Exclude these starts from all estimates. |
| Discovery | 256 | Fit rules, assemble example windows, rank hypotheses and select candidate circuits. |
| Validation | 128 | Choose secondary rule complexity, calibrate the language procedure and verify matched trial coverage. |
| Locked neuron test | 256 | Score mathematical and text explanations once. Estimate uncertainty for this fixed controller. |
| Paired steering test | 128 | New starts with two symmetric goals per start. Test every unit in both directions. |
| Later circuit test | 256 | Unused starts for reconstructions after all neuron studies. Keep them sealed until the circuits are frozen. |

**Sampling.** For the natural task, keep the original random goal law, uniform in angle and radius up to 10 from the world origin. Reproduce the original reset as a compatibility check. Use independent body and goal streams for the main analysis because the [goal wrapper](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L85-L118) can pass the same seed to [Ant’s reset](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.0/gymnasium/envs/mujoco/ant_v4.py). Clearly label this modification. Sample up to 32 pre-action frames spaced evenly within each trip and weight each trip equally. Retain the full trajectory for replay. Never restrict analysis to successes.

**Competence check.** First measure the unmodified actor. From the same starts, compare its first-hit rate, time to target including capped misses, and progress with zero actions, random legal actions and an actor following an independently shuffled goal. Keep the scored goal unchanged. Require the paired lower 95% bound for the hit-rate gain over shuffled goals to exceed zero before interpreting the policy as reliably using its goal. Keep failed checks as negative results and investigate version mismatches before moving on.

## H1 · Primary test of individual neurons

**Prediction.** On new episodes the average score for the network’s own coordinates will exceed the score for random mixtures of the same layer. The tested meaning of “easy to explain” is accuracy at a fixed rule complexity. A different family of rules may give a different answer.

1. Within each layer, center each neuron and divide by its standard deviation on discovery data only. Log inactive, constant and rare units separately. Exclude exactly constant discovery units from the varying subspace before rotating. Keep them in the inventory, intervention tests and language workflow. Report any that later vary.

2. Compare the original standardized vector z with 32 independently drawn [uniform orthogonal transformations](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html) Qz per layer. Orthogonal transformations mix coordinates while preserving total squared length. Do not separately rescale the mixtures. Invert the transform and standardization before feeding the next layer, and verify unchanged actions. A signed permutation should preserve the aggregate score.

3. Fit one [depth-three regression tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) per coordinate, with squared error, at least 1% of discovery weight per leaf and identical input fields. Use only the 29 current physical and goal observations. Exclude the action, reward, future frames and neuron ID. A single shared tree can make the split criterion invariant under rotations. [Wang et al.](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=18) give a locomotion precedent, and [Bau et al.](https://openaccess.thecvf.com/content_cvpr_2017/papers/Bau_Network_Dissection_Quantifying_CVPR_2017_paper.pdf#page=5) motivate the rotation control.

**Score.** For layer ℓ and basis Q, compute the total squared prediction error per frame across its coordinates, average within each trip, then average the trips. Call this Eℓ(Q). Compute Dℓ in the same way using the squared length of z. The score is **Sℓ(Q) = 1 − Eℓ(Q) / Dℓ**. The baseline predicts each discovery mean. Zero matches that baseline. Keep negative values. Flag any zero denominator as undefined.

**Primary effect.** For each layer subtract the mean score of its 32 rotations from its native score. Average these four differences with equal layer weights to obtain Δ. Calculate 10,000 paired bootstrap replicates, resampling whole test resets and rotation draws separately, then recomputing the scores. Keep methods paired on each sampled reset. Report the 95% percentile interval, rotation variability and per-layer estimates. This adapts [crossed resampling](https://arxiv.org/abs/0712.1111) and conditions on the fitted rules and this checkpoint.

**Decision.** A lower bound above zero supports the proposed advantage. An upper bound at or below zero contradicts it. Otherwise report uncertainty. Flag separately whether the lower bound exceeds 0.02 absolute skill, a proposed practical margin. A gap of 0.02 corresponds to two percent of the common baseline error. The planned reset count is a starting precision budget, with no power guarantee.

**Alternative explanations.** Repeat with relative goal inputs withheld, body-relative coordinates, shallower and deeper trees, and short symbolic formulas. Compare first-layer units to random rectified features on the same observations, matching activation frequencies on discovery data. This does not train a new policy. A gain over rotations alone could reflect the architecture’s nonlinearities. It cannot establish that reinforcement learning created the advantage.

## H2 · Do words predict activity?

Local **Qwen 3.5** writes every explanation first. Give it 12 discovery observations per target, four each from the highest, middle and lowest activity bands. Resolve ties by a fixed random draw, flag any bands that coincide and allow “no discernible pattern.” Ask for a physical rule, exceptions and a prediction. Hide fitted equations, weights and future outcomes. Freeze the descriptions before testing.

**Blind evaluation.** Local **Gemma 4** sees the frozen description and pairs of unseen observations without neuron identities or activity. Software scores its predictions. This adapts [Goodfire’s detection task](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) and [automated explanation scoring](https://openai.com/index/language-models-can-explain-neurons-in-language-models/). Draw 32 common pairs from 64 distinct starts in the locked neuron test, one uniformly sampled pre-action frame per trip. Choose frames without consulting activations and randomize the two positions once per pair. Keep the same order within each pair for all units. Use the first preselected rotation per layer as a matched control. Score shuffled descriptions by permuting the corresponding predictions within each layer and type. Include no-description and deliberately wrong prompts. Score a separate active-versus-quiet panel for sparse units. Report constant units without dropping their records.

**Calibration.** Use 128 balanced synthetic pairs per evaluator with known rules about goal direction, joint bends or speed. Require at least 80% correct on exact descriptions, at least a 10 percentage point advantage over deliberately incomplete or reversed descriptions, and 40–60% without a description. These proposed checks adapt [Oikarinen et al.](https://lilywenglab.github.io/Neuron_Eval/). Freeze prompts, model digests and formatting before the final test.

**Score.** Compute the mean gain in pair accuracy over 100 fixed shuffled assignments. Use 10,000 paired bootstrap draws over the independent pair blocks, retaining all neurons in each block. A lower 95% bound above zero supports useful text for this evaluator. Report native and rotated gains separately and their difference. Give exact ties half credit and show the untied-only score too. Count missing or invalid predictions as failures and report coverage. If calibration fails, label the text evidence inconclusive. The primary numerical test remains independent.

**Scope of inference.** H1 is the only primary comparison. H2, steering, sensitivity and reconstruction are separate secondary tests. Publish the entire inventory, including negative scores, disagreements, failed evaluations and uninformative neurons. Do not count frames, neurons or rotations as independent policy training seeds.

## H3 · Does one neuron steer the ant?

**Prediction.** Changing the activity of a neuron that distinguishes two destinations will shift the ant’s position toward the alternative destination more than matched control changes do. The shift could also be absent, reversed or indistinguishable from general disruption.

### Two goals, one starting state

1. Draw a new body state and an independent uniform axis e in the horizontal plane. Let n be its perpendicular and p₀ the starting position. Place the two goals at **g± = p₀ + 5(e ± n)/√2**. They lie five units away, 90° apart. The axis is random in world coordinates, so the two sides do not depend on the ant’s heading.

2. Get the policy’s response to both goals without stepping the simulator. The original task is the recipient. The alternative goal supplies the donor value. Restore the exact same physical state and keep the original goal throughout the intervention run.

3. Copy a single neuron’s activity after its nonlinearity from donor to recipient for **one action only**. All other units in its layer stay unchanged. Let the remaining network compute the action, advance the simulator and resume the unmodified policy. Run both swap directions from each start. Preserve zero differences.

4. Test all 1,024 neurons across 128 new starts. Measure the first action and five decisions of movement. Keep 25-decision results as a separate recovery test for the frozen candidates and matched controls. For those same candidates also follow the complete trip to first arrival or the time limit. Absorb at the first hit for shorter displacement summaries.

### What to measure

Let u be the unit vector from the recipient goal to the donor goal. Compute **d₅ = (p₅,swap − p₅,original) · u** in simulator distance units. Positive values indicate more displacement toward the donor side. Average the two directions within the starting state before doing statistics. The endpoint measures sideways displacement. Body rotation is a separate measurement.

| Evidence | Measurement | Interpretation |
| --- | --- | --- |
| Motor output | Eight changes in commanded torque, before and after squashing | The policy output changed. |
| Early displacement | Signed shift after five decisions | The movement changed in a predicted direction. |
| Recovery | Signed shift after 25 decisions, speed and body orientation | The controller compensated or the effect persisted. |
| Task performance | Original-goal first-hit rate, capped time to hit, falls | The change affected reaching the destination. |

### Controls from identical starts

- **No change.** Restore the state and copy the neuron from itself. The unmodified replay and all unchanged actions must match.

- **Whole layer.** Copy every unit at once. The motor command must reproduce the donor’s command. Also measure its one-step pulse effect at five decisions to check whether the short test can detect movement.

- **Whole goal.** Keep the alternative destination visible on every step. Verify actual motion toward that destination. A controller that cannot follow the goal cannot establish a steering mechanism.

- **Random neuron.** Compare with swaps of other neurons from the same layer, matched on discovery activity frequency and typical size of the swap. Prespecify nearest matches and reuse their paired rollouts.

- **Random direction.** In the same layer add a random unit vector times the actual swap’s raw Euclidean length. Flag values outside the native activation range. This is a perturbation sensitivity check. Keep it separate from valid donor swaps.

- **Loss of function.** Replace the neuron with its discovery mean and, separately, with zero. Compare with matched peers. Test a sustained change separately from a one-decision pulse. Do not equate loss of balance with selective steering.

These controls build on [Rush et al.’s robot ablations](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full), [Zhang and Nanda’s intervention analysis](https://arxiv.org/abs/2309.16042) and [Makelov et al.’s warning about misleading activation swaps](https://arxiv.org/abs/2311.17030). Their results do not predict the outcome for this Ant.

### Choosing and testing specific claims

Run a separate discovery screen on 32 of the discovery starts using the paired goal construction. In each layer select at most one candidate with a positive mean donor shift, ranked by that shift. Break ties by lower unit index. Freeze its direction, proposed physical rule, test horizon and controls before accessing any steering test outcomes. If none qualify, record that fact. Still test and display every neuron.

For each candidate, compare the sign of the fixed tree’s predicted donor-minus-recipient activation with the observed sign on held-out pairs. Score correct signs as one, opposite signs as zero and ties as half. Compare with the mean of 100 fixed permutations of the tree assignments within its layer. Record jointly inactive pairs. A steering label requires a positive prediction advantage, positive d₅ and a gain over each of two controls, the mean of eight matched peers and the mean of eight perturbations of matched size. Use one random perturbation for each remaining neuron and report its results as exploratory.

For each frozen candidate, resample whole starting states 10,000 times and preserve both directions and all control pairs. For the four layers and four required contrasts, use simultaneous one-sided lower bounds by taking the 0.05/16 bootstrap quantile for each contrast. Use the same correction even when fewer candidates qualify. Report effect sizes and unadjusted two-sided intervals too. These are approximate intervals conditional on the specified control draws. Verify their behavior on null controls in the pilot before freezing the analysis.

**Failure rules.** A failed no-change or whole-layer equality check stops attribution until corrected. If sustained goals work but the whole-layer pulse has no detectable five-step effect, flag low sensitivity. If only one of several outcome measures changes, name it explicitly. An uncertain estimate cannot prove absence. A single-neuron effect does not establish that the neuron is necessary, sufficient or the sole route.

## H4 · Can a smaller circuit reproduce the behavior?

Start this phase only after the neuron studies across all agents. First check exact contributions in the one-hidden-layer MountainCar. Next test connections between layers in its deeper controller. Apply the same approach to PointMass, Swimmer, Hopper, BipedalWalker and finally Ant.

1. **Find candidate paths.** Use discovery evidence to connect physical features to units, later units and actions. Intervene on a sender, then restore a proposed receiver to its baseline value. Also change just the proposed connection’s contribution. Compare with random connections matched by layer and weight magnitude. Record redundancy and cases where two changes together have a different effect from the sum of their individual effects.

2. **Build competing explanations.** Fit a short decision tree and a [symbolic regression](https://arxiv.org/abs/2305.01582) expression to each unit. For the expression, start with addition, subtraction, multiplication and absolute value, at most 15 expression nodes and fixed search budgets across controls. Compare with the discovery mean and a linear rule. Pick the simplest expression within validation tolerance. Retain the original calculation as an upper reference.

3. **Replace progressively.** Try one unit, linked groups, whole layers and all layers together. Derive proposed rules only from currently available observations or retained upstream outputs. Count remaining original weights, rule terms, input features and active paths. Report separately a direct observation-to-action imitation, a partial replacement and a complete replacement. An exact restatement of the weights earns no simplification credit.

4. **Test in motion.** Use fresh starts, the untouched controller, an equally sized random replacement, a constant-output replacement and an equal-budget direct action rule. Measure one-step action error on shared states and performance with each version controlling its own body. Repeat on new poses, goal angles, target distances and small prespecified disturbances. Test whether the same internal intervention still changes behavior as predicted, following [causal abstraction work](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf).

**Proposed acceptance margins.** On the reserved 256 starts, require a paired lower 95% bound above −5 percentage points for success-rate difference on arrival tasks. For forward movement, require the lower bound on mean forward speed minus 95% of original mean speed to exceed zero, with the original speed positive. Report falls separately. Require an upper 95% bound below 5% of action range for normalized mean absolute action error. Check that the signed steering contrast remains positive for previously supported steering paths. These are proposed engineering tolerances, not field standards.

Use validation data to choose the smallest candidate that meets the proposed margins and freeze it before testing. If none meets them, test the closest validation candidate as a diagnostic and report failure. Show the full validation curve and keep any extra test-set comparisons exploratory. Passing behavioral margins supports fidelity on the tested distribution. Stronger mechanistic claims also require interventions on corresponding internal parts.

## Binding implementation details

- Use independent deterministic streams from master seed 20261229. Assign unique disjoint namespaces to splits and interventions. Publish the exact generator before collecting outcomes. The goal threshold of 0.20 comes from training. Use an externally monitored continuing task. For a time-zero hit include that start in arrival and its initial observation in the explanation sample, with no simulator action. Cap timeouts at 1,000. For controls without a success, still evaluate progress and falls.
- Use population standard deviations with equal trip weights, and select up to 32 frames uniformly spaced including first and last. Report the active dimension. Average across all eligible varying coordinates. Record discovery-constant neurons explicitly. Numerical equality checks compare frozen implementations independently. Archive the same rows for all methods, signed permutation checks and rotations.
- Matched H3 peers minimize squared Euclidean distance in average percentile ranks of discovery positive fraction and median absolute donor change including zeros, excluding self. Break ties by unit index. An identically zero contrast cannot pass. Report the number of nonzero reset effects. Do not select candidates from locked episodes. Changes that create negative coordinates after rectification are off-manifold sensitivity controls.
- Score the signed H3 contrasts using the five-decision endpoint. Record mean effects and simultaneous lower limits as specified above. Correction applies to four layers and four required contrasts, irrespective of how many pass the screen. Do not promote exploratory findings into primary tests.
- Run Qwen 3.5 before Gemma 4. Use independently seeded examples and pin all prompts and model digests before scoring unseen cases. Keep numerical tests independent of all language-model scores. No hosted inference.
- Report the full curve of error versus rule size on validation. A direct copy of weights verifies code only. Follow-up architectures are descriptive comparisons, even if they correlate with an observed effect.
