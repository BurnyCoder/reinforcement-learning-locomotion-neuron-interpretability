# Pre-run code review

**Follow-up after corrections.** The simulator, split, bootstrap, steering and secondary tests passed, including a new corrupt-sample check and a numerical reconstruction of the saved linear error. The language tests passed separately on synthetic calls. The implementation now checks digests on resume, rejects post-freeze discovery rewrites and tests action preservation after basis inversion during fitting. The pilot null is an exact no-op and cannot validate the coverage of the lower bootstrap tail. The cyclic wrong-goal interval is approximate because a goal can supply another row's control. Keep these limitations in mind when reading [the pilot](../summary.md).

This static review follows the [frozen protocol](../preregistration.md) through the Ant entry point, simulator, analysis, language prompts, reporting and tests. It records findings at first inspection. No policy, language model, simulator or tests were run for this review. A subsequent fix needs its own verification.

## What matches the design

- [Rollouts](../../src/locomotion/rollouts.py) score the original goal even when the actor sees the wrong one. They preserve time-zero hits and take one initial observation in that case. The [adapter](../../src/locomotion/ant.py) retains the original target instead of applying the [upstream replacement on arrival](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L93-L118).
- [H1](../../src/locomotion/rules.py) gives each trip equal total weight. Discovery statistics precede test evaluation. Each coordinate has a separate depth-three tree and the [weighted minimum leaf fraction](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) is applied to sample weights. The bootstrap recomputes energy ratios on common reset draws and resamples rotation banks. I found no use of locked labels to choose the primary trees.
- [H2](../../src/locomotion/language.py) uses a common panel of distinct starts, freezes discovery descriptions and counts invalid replies as failures. [H3](../../src/locomotion/steering.py) selects candidates in discovery, preserves both swap directions within reset and requires four simultaneous contrasts. These checks support separate predictive and causal interpretations.

## Findings and required verification

| Priority | Risk found in the initial code | Verification before relying on the result |
| --- | --- | --- |
| Blocking for secondary analysis | In [secondary.compare](../../src/locomotion/secondary.py), both the coefficient matrix and its loss were passed as `linear` to the archive writer. [Python rejects duplicate keyword arguments](https://docs.python.org/3/reference/expressions.html#calls). | Give the matrix its own key. Run the synthetic [archive and replay test](../../tests/test_secondary.py) and check dimensions of both arrays. |
| High for resumed runs | Presence of an episode or a rotated error file alone could allow stale data after a changed input. The [initial manifest](../../src/locomotion/freeze.py) binds discovery data but cannot bind a future test sample. | Bind each cache to the source inputs, checkpoint and split. Check IDs and seed order on resume. Change one synthetic input and confirm that the old cache is rejected. |
| High for the lock | The [entry point](../../run.py) initially omitted the manifest check for language scoring and allowed preparation commands to rewrite frozen files. | Require the same lock for every held-out analysis. Reject a changed model, prompt, discovery rule or candidate list. Keep amendment history. |
| High for H1 interpretation | Algebraic inversion in standardized coordinates alone leaves downstream action equivalence unchecked. A discovery-constant unit can vary later. | Reinject inverse-transformed values through the frozen actor on fixed observations. Check unchanged actions, signed permutations, active dimensions and newly varying units. Report undefined energy explicitly. |
| Reporting | The initial [renderer](../../src/locomotion/report.py) emphasized pilot summaries and H1. Pilot evidence cannot support held-out claims. | Separate pilot and final outcomes, including calibration failures, steering contrasts and denominators. Recompute from archived records before publishing and mark missing phases explicitly. |

## Inference limits

The cyclic permutation of wrong targets reuses each destination across rows. The paired competence interval treats reset pairs as independent and may miss dependence induced by the permutation. Label it approximate and check sensitivity with fresh independently sampled distractors before generalizing a marginal result. The preregistered comparison remains the decision rule.

The [language panel](../../src/locomotion/language.py) retains discovery-constant coordinates unchanged in both bases. Disclose how many were copied and report a sensitivity analysis restricted to genuinely rotated coordinates. A null result on nearly all tied pairs is weak evidence about the description. For steering, an exact sham is a replay check. It cannot certify statistical coverage of the lower bootstrap tail. Distinguish that check from a stochastic null simulation.

The current scope is Ant. Evaluation of later policies and held-out circuit reconstruction require separate review. This inspection provides no evidence of a particular direction of effect.
