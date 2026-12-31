# Methods and validity checks

The [sustained intervention](ant-clamp-protocol.md) measures signed displacement in the frame of the initial goal vector, and unwrapped torso yaw separately. [MuJoCo state](https://mujoco.readthedocs.io/en/2.3.7/APIreference/APItypes.html#mjstate) includes solver history in addition to the observable pose. Branches restore all integration state. The offline renderer only needs pose and velocity to compute the geometry. [Bootstrap resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) preserves complete starts, avoiding false replication from multiple frames or random directions in a single trip.

The study adapts established techniques to [Farama’s GoalReachAnt](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/tree/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze). H1 is the primary comparison. H2–H4 ask separate questions about language, intervention and reconstruction. The sampling budgets, matching rules and acceptance margins are study choices. The sources below motivate methods and explain their limitations.

## What is the experimental unit?

**Transfer clarification added during the Ant run.** Two visits within one trajectory share a controller history. The [transfer protocol](transfer-protocol.md) pairs matched visits within the reset. We retain both directions in the reset average and resample whole resets. An unmatched reset contributes to the denominator for coverage and is never paired to a convenient donor after seeing the edit. The interpretation is conditional on eligible visits. [Henderson et al.](https://arxiv.org/abs/1709.06560) discuss distinct variation across training runs. Many simulator resets still describe one set of learned weights.

A reset draws a new starting condition. Its frames, alternate goals, edited trajectories and controls belong together. Splitting adjacent frames across discovery and test would let the rules exploit nearly repeated poses. Counting those frames as independent would also understate uncertainty, a form of [pseudoreplication](https://doi.org/10.1186/1471-2202-11-5).

Separate the engineering pilot, discovery, validation, locked neuron evaluation, paired steering evaluation and reserved circuit evaluation by reset. Preserve unsuccessful trips. Count a time-zero arrival as a hit and retain its initial observation for prediction without taking a simulator step, following the [binding protocol](preregistration.md#binding-implementation-details).

The [source wrapper](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L85-L154) can seed its goal and body with the same integer. Check the original reset for compatibility. Separate these streams in the main analysis, preserving the uniform angle and uniform radius law about the world origin. Uniform radius places more probability per unit area near the center than sampling uniformly over a disk.

Keep the original target when scoring the first hit. Use the radius from the [training configuration](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L27-L54). Compare the unmodified actor with zero commands, random commands and a misleading goal while scoring the same destination. A paired advantage over the misleading goal is the competence check for interpreting steering.

## H1 · Physical rules at a fixed complexity

[Wang et al., Appendix E.2](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=19) fit regression trees to HalfCheetah units. Their regressors require ten percent of training samples per leaf, use Friedman's improvement score and apply cost-complexity pruning. The one percent sample-count threshold in the same paragraph applies to their separate path classifier.

The [Ant protocol](preregistration.md#h1--primary-test-of-individual-neurons) also sets a depth limit of three. Its [implementation](../src/locomotion/rules.py) fits a separate [regression tree](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeRegressor.html) per varying coordinate with squared error, no cost-complexity pruning and at least one percent of discovery **weight** per leaf. Each trip has equal weight divided among its sampled observations, including the initial observation for immediate arrivals. The predictors are the current body and goal inputs. Comparing native and rotated targets under these shared limits tests predictability under this particular choice of model complexity. It does not reproduce the original HalfCheetah comparison.

**Scale and direction.** Positive rescaling of a ReLU and inverse rescaling of its outgoing weights preserve the network’s function ([Neyshabur et al.](https://proceedings.neurips.cc/paper_files/paper/2015/file/eaa32c96f620053cf442ad32258076b9-Paper.pdf#page=2)). Center and scale each varying unit with discovery data. Call this vector $z$. Track exactly constant discovery units outside the rotation and report any that later vary. Keep their original values when checking that the transformation preserves the policy.

Compare $z$ with $Qz$ for independent [Haar orthogonal matrices](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html), which sample orientations uniformly and can include reflections. Apply $Q^\top$ and undo standardization before continuing through the actor, adapting the [change of basis in Network Dissection](https://arxiv.org/pdf/1704.05796#page=5). Check the original action and use signed permutations as a control for the score.

**Why separate trees matter.** For any fixed leaf, its weighted mean transforms from $\bar z$ to $Q\bar z$. Orthogonality gives $\|Q(z-\bar z)\|^2=\|z-\bar z\|^2$. A tree sharing all splits across outputs can therefore give every candidate split the same aggregate gain before and after rotation. Separate trees let each coordinate choose its own splits.

**Score and inference.** Let $A$ average within trip and then across trips. For layer $\ell$, let $f_Q$ collect the scalar predictions and define

$$
S_\ell(Q)=1-\frac{A\!\left[\|Qz-f_Q(x)\|^2\right]}{A\!\left[\|z\|^2\right]}.
$$

The common denominator measures squared error from predicting discovery means. Keep negative scores and flag zero denominators. Rescaling after rotation would change the comparison. Average the native advantage over the rotation mean within each layer, then give each layer equal weight.

Resample entire test resets and rotation draws separately, preserving pairs and recomputing the ratios. This adapts [Owen’s crossed bootstrap](https://arxiv.org/pdf/0712.1111). The percentile interval is approximate and conditional on the fitted rules and checkpoint. It omits discovery refitting and policy training variation. Report rotation variability and layer estimates alongside the pooled interval.

Withholding goal inputs, changing to body coordinates and comparing frequency-matched random rectified features address different alternatives. A native advantage could reflect how the architecture transforms inputs or how the chosen rules partition physical coordinates. It cannot alone identify a learning effect.

## H2 · Blinded use of descriptions

Adapt [Goodfire’s detection task](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) to ranking activations on physical observations. Freeze descriptions from high, middle and low discovery observations before exposing new pairs. Use the same randomized pair order for all targets, with no unit names, example responses, future outcomes or correct labels available to the reader. Ant omits timestamps. [Swimmer](../src/transfer/prompts.py) includes the remaining time fraction because the controller observes it.

Because each row of reader predictions uses the same observations, permuting prediction rows within layer and target type estimates performance with reassigned descriptions. This control relies on identical prompts apart from the description and independent reader contexts. Also test missing and deliberately flawed descriptions. Calibrate on known physical rules as motivated by [explanation sanity checks](https://proceedings.mlr.press/v267/oikarinen25a.html).

Resample observation pairs together with all corresponding predictions. Show ties, invalid responses and coverage. Keep the sparse-unit panel separate because selecting pairs by response strength changes the question. A failed calibration leaves the language evidence inconclusive.

## H3 · From an activation to movement

Restore the [MuJoCo integration state](https://mujoco.readthedocs.io/en/stable/programming/simulation.html#state-and-control), target, wrapper state and random streams. Check a self-swap and require a whole-layer donor swap to reproduce the donor action. Record both the [actor’s pre-squash mean](https://stable-baselines3.readthedocs.io/en/master/_modules/stable_baselines3/sac/policies.html) and bounded command. A raw change near saturation can barely affect the command.

For one decision, replace a single post-ReLU value while retaining the recipient goal. Project the difference in position after five decisions onto the unit vector **from recipient goal to donor goal**. This measures a sideways shift toward the donor side. Average both directions within each reset. Report later recovery, body orientation, falls and original-goal arrival separately.

Compare with matched peers and equal-length random perturbations. Flag out-of-range values. A sustained goal change checks responsiveness, while a whole-layer pulse checks sensitivity at the short horizon. Mean and zero replacements test loss of function, as distinct from the donor substitution. [Rush et al.](https://doi.org/10.3389/frobt.2024.1324404) and [Makelov et al.](https://arxiv.org/pdf/2311.17030) motivate these controls.

Freeze at most one discovery candidate per layer. Its steering label requires successful prediction of the activation change over reassigned rules, a positive displacement, and positive differences from both control classes. Use [Bonferroni allocation](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm) across the full family of planned one-sided bounds even if some layers have no candidate. This controls multiplicity only to the extent that the individual bootstrap bounds have adequate coverage. Report unadjusted intervals too. The all-unit map remains exploratory.

## H4 · Reconstruction

After the neuron studies, compare constant, linear, tree and [symbolic regression](https://arxiv.org/pdf/2305.01582) replacements. Fix operation and complexity budgets. Select on validation and reserve new starts for the chosen circuit. Count retained weights and required observations. An expression that expands the original weights verbatim supplies a reference calculation without simplifying it.

Measure action error on shared observations and task performance under the replacement’s own trajectories. Require a corresponding intervention test for a mechanism claim, following [causal abstraction analysis](https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf). Preserve failed reductions and distinguish diagnostic comparisons from the locked test. Report assumptions, uncertainty, source licenses and reproducibility details following the [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist).

## Checking kinematic measurements

[legged_gym](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py#L755-L815) uses projected gravity, body height and foot airborne time. The [new Ant analysis](ant-posture-protocol.md) observes vertical axis components, torso height and distances above the floor under [Ant's own XML](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). Verify analytical geometry against [MuJoCo forward kinematics](https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-forward). Use the distal end for one leg and all collision geometry for whole-body clearance.

## Exact comparison for observation names

For [field selection](field-protocol.md) the statistic is linear in a rule’s weights on observation names. Its expected value under uniform reassignment is computable by replacing each weight vector with the mean in its layer and basis. Test this identity by enumerating a small block. Resample whole pairs as in the [original reader](../src/locomotion/language.py). This reassignment control leaves observations intact. As with other [correlated-feature analyses](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html), predictive information alone cannot establish that the policy relies uniquely on a field.

## Interaction between a goal and a hold

Cross both warm-up directions, both current goals and both hold conditions within each reset, following the [NIST full factorial design](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3331.htm). Report an unscaled difference of paired differences in physical units. Use [paired percentile resampling](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), resampling complete bodies so the two warm-ups and all branch comparisons stay together. The same [simultaneous bound convention](preregistration.md) applies with the family size fixed by this specific question.

## Paired decisions at a ceiling

Compare success using two off-diagonal counts. A gain is an arrival only by the replacement and a loss is an arrival only by the reference. The difference of their probabilities equals the difference of the two success rates. Identical trips within a pair are allowed. A sample with no disagreements has a degenerate ordinary resampling interval, even though failures remain possible on unseen starts.

Use [exact one-sided binomial limits](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) on gains and losses separately. Subtract the upper loss limit from the lower gain limit. By the union bound the probability that either individual limit misses is at most the sum of the two error budgets. This is conservative, assumes independent resets from the specified law, and does not require independence of gain and loss within a reset. For alternatives see [Tango on matched proportions](https://www.eiti.uottawa.ca/~nat/Courses/csi5388/Tango.paired.pdf). The original margins in [H4](preregistration.md#h4--can-a-smaller-circuit-reproduce-the-behavior) are engineering choices. A joint pass requires every condition. Other comparisons describe uncertainty and cannot rescue a failed condition.

For a single hidden layer, write the raw command as an intercept plus a sum of outgoing weight times response. A donor swap changes one term by the weight times the donor minus recipient response. A nonlinear output can hide large changes or create an interaction between otherwise additive terms. Use the actual [ARS activation and output mapping](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib/blob/v1.5.0/sb3_contrib/ars/policies.py) with [stored observation moments](https://github.com/DLR-RM/stable-baselines3/blob/v1.5.0/stable_baselines3/common/vec_env/vec_normalize.py) and [the matching Gym dynamics](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py). The weighted least-squares fit uses [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). The tree uses [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).
