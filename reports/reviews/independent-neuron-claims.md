# Independent review of Ant prediction and the language experiment

**Judgment.** Retain the narrow Ant result. On this checkpoint, a separate shallow tree for each original coordinate predicts held-out responses better in aggregate than the same procedure after random orthogonal changes of basis. The lower confidence limit exceeds the [registered practical margin](../preregistration.md#h1--primary-test-of-individual-neurons). The language evidence remains inconclusive on every controller because the reader failed the known-answer checks. A failed reader cannot tell us whether the writer's descriptions were useful to people.

## What the archive supports

The [independent calculation](../../scripts/verify_neuron_claims.py) imports no study code. The tables below come from its [machine-readable output](../../results/independent/neuron_claims.json). The original [Ant predictions](../../results/ant-sb3/rules/summary.json), [Ant language results](../../results/ant-sb3/language/summary.json) and [transfer records](../../results/transfer/) remain intact.

<!-- begin computed -->

**Ant H1.** Across 256 held-out resets the original coordinates scored 0.17588 and the mixtures scored 0.11603. The difference was 0.05985 with a 95% interval of [0.05096, 0.07246].

**Post hoc sensitivity.** Reset 70 contributed 52.94% of the deepest layer’s baseline error. Omitting each reset in turn gave differences of 0.05954 to 0.06544. Omitting each layer in turn gave 0.03368 to 0.07864. Keeping the fitted rules fixed and scoring only the 250 trips with actions gave 0.05965 [0.05080, 0.07211].

| Ant control | First hit | Mean steps | Mean return |
| --- | ---: | ---: | ---: |
| actor | 99.61% | 51.34 | 873.97 |
| zero | 2.73% | 972.66 | 969.78 |
| random | 7.42% | 930.19 | -473.10 |
| shuffled | 4.30% | 957.39 | -1760.10 |

The actor’s hit rate exceeded that with shuffled goals by 95.31 percentage points [92.58, 97.66].

**H2.** The first three scores measure accuracy on known validation rules. The last column counts ordinary held-out batches that returned exactly ABABABAB across both bases.

| Controller | Exact | Reversed | Absent | Calibrated | Alternating / batches |
| --- | ---: | ---: | ---: | --- | ---: |
| ant-sb3 | 49.22% | 50.78% | 53.12% | No | 8168 / 8192 |
| car-ars | 51.56% | 46.09% | 50.78% | No | 1 / 128 |
| car-ppo | 52.34% | 47.66% | 53.91% | No | 43 / 1024 |
| pointmass | 60.94% | 49.22% | 51.56% | No | 89 / 4000 |
| swimmer | 63.28% | 57.03% | 62.50% | No | 189 / 1024 |
| hopper | 49.22% | 44.53% | 50.78% | No | 1240 / 4096 |
| walker | 52.34% | 50.78% | 53.12% | No | 495 / 1024 |

<!-- end computed -->

## Primary question and threats to validity

**Selection and leakage.** The [prospective design](../preregistration.md#data-and-separation) separates discovery, validation and test resets. The [amendment](../amendment-01.md) retires the first engineering implementation. The verifier uses the corrected archive. It checks the three split inventories, recorded seed identities and sample digests. For Ant it also checks selected observations and activations against every corresponding original trip, including failures and starts already at the target. An initial observation can enter the prediction test even when the actor issues no command. Matching digests establish record consistency. They cannot establish who accessed data before the recorded freeze or exclude all informal exploration.

**Scoring.** The [tree code](../../src/locomotion/rules.py) uses the [weighted leaf constraint in scikit-learn](https://scikit-learn.org/1.7/modules/generated/sklearn.tree.DecisionTreeRegressor.html) and draws [Haar orthogonal matrices with SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html). These transformations can include reflections. A common multivariate tree could make the split objective invariant. This design instead fits each coordinate separately. The verifier recomputes discovery means and scales with equal total weight per trip. It evaluates saved native tree thresholds on the test observations and divides pooled squared error by pooled error from predicting the discovery mean. Averaging individual neuron scores would answer a different question.

**Uncertainty.** The registered interval resamples whole resets and rotation banks separately, preserving method pairing and common resets across layers. This adapts [Owen’s crossed resampling](https://arxiv.org/pdf/0712.1111) to a nonlinear ratio. That paper does not establish exact coverage here. The interval conditions on the fitted discovery rules and one policy. Training-seed variability, architecture effects and the effect of learning require other evidence. See [Agarwal et al.](https://proceedings.neurips.cc/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf) and the [NeurIPS guidance on variation](https://neurips.cc/public/guides/PaperChecklist).

**Leverage.** Equal trip weights do not bound how much a trip can contribute to squared error. The deepest layer is especially sensitive to unusually large standardized responses. The post hoc checks above retain the registered direction if any single reset or layer is omitted and when only trips with actual commands are scored. These are checks of stability within the archive. They do not address policy seed sensitivity, and the pooled result does not imply a benefit for each neuron.

**Reward and outcomes.** [Farama's reward](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L126-L150) includes survival and action cost along with motion toward the goal. The [study harness](../../src/locomotion/rollouts.py) stops accumulating reward at first hit or timeout. Zero actions accumulate a larger average return while reaching the goal much less often. Return therefore gives a misleading ranking for arrival in this setup. The [registered competence gate](../preregistration.md#data-and-separation) uses first hits. Its paired interval reuses the realized goal shuffle. Donors are other starts in the same permutation, so the interval omits uncertainty over a fresh random reassignment. The observed performance gap is large. These checks do not prove the absence of all reward exploitation.

## Why language scores cannot establish a positive result

**Blinding and controls.** The verifier reconstructs discovery example ranks, text from the raw writer outputs, the common pairs and response ordering, including the first rotation in each layer. It checks printed observations, decodes archived answers, compares the reversed and missing-description controls, and verifies sparse-pair labels where present. It recomputes the [registered](../preregistration.md#h2--do-words-predict-activity) within-layer shuffles, half credit for valid responses on ties, zero credit for invalid outputs and paired intervals. The [transfer plan](../transfer-protocol.md#numerical-and-language-comparisons) uses sampled frames. Ant draws from the full trip archive. [PointMass calibration](../amendment-02.md) uses early validation frames. The test still includes later states, some indistinguishable at the displayed precision.

**Dependence and calibration.** The reader gives a sequence of answers within each request. Earlier answers can affect later ones. Resampling pairs preserves dependence across neurons for a given pair but can split the questions within a request. The stored per-batch gains and repeated-answer counts provide diagnostics. They do not identify the cause of the pattern. Treat the pair intervals as descriptive, including intervals entirely above zero. The [known-answer and reversed-rule checks](../../src/locomotion/language.py) are specific to this project, consistent with the broader need to test metric sensitivity emphasized by [Oikarinen et al.](https://proceedings.mlr.press/v267/oikarinen25a.html). Testing field names in isolation is a [different outcome](../field-protocol.md). It cannot rescue the original hypothesis.

## Reproduction and limits

Run `uv run --frozen python scripts/verify_neuron_claims.py` from the repository root and `uv run --frozen pytest -q tests/test_neuron_claims.py` for small counterexamples. The script uses archived arrays and text only. It never invokes a policy, simulator, language model or optimizer. It uses stored [rotated error vectors](../../results/ant-sb3/rules/errors/) because the rotated fitted trees are absent. It verifies aggregation and intervals but cannot independently attest to every rotated fit from those losses alone. The transfer language checks use the saved samples, without reconstructing the full transfer simulations.

**Recommendation.** Keep the failed calibrations visible. Before any new language experiment, freeze a new protocol with an independent calibration gate and either one question per call or enough independent request groups for inference. Keep the current test outcomes separate. These checks identified no reason to retrain the controller.
