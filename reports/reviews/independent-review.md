# Independent scientific review of locomotion neuron interpretability

**Recommendation — retain the primary result with narrower claims.** On the released Ant checkpoint, shallow trees predict native coordinates better in aggregate than random orthogonal mixtures. This supports a statement about predictive accuracy at a fixed rule complexity. It does not show that learning created the advantage, that these are the easiest possible coordinates, or that a particular neuron normally steers the animal. I found no defect in the corrected architecture or scored trials that requires GPU retraining.

[Snapshot under review](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/c45201ae) · [Retrospective audit design](independent-scope.md) · [Original hypotheses](../preregistration.md) · [Controller selection](independent-replay-protocol.md)

## Evidence and decisions

| Question | Assessment | What could change the assessment |
| --- | --- | --- |
| Does Ant use its goal? | [Supported for this checkpoint](independent-controller-replays.md). Reusing goals introduces dependence, but a conservative post hoc bound remains positive. | A mismatch in scored destinations, a failed unchanged replay or a nonpositive lower bound would undermine this interpretation. |
| Are neurons easier to predict? | [H1 supported](independent-neuron-claims.md), including the practical margin. The sign survives deletion of each start and layer. A first-layer random-feature control is easier to predict. | A different rule budget or policy can reverse the ordering. The uncertainty is conditional on the checkpoint and fitted rules. |
| Do natural-language explanations help? | [H2 inconclusive](independent-neuron-claims.md#why-language-scores-cannot-establish-a-positive-result). Every reader calibration failed. Response patterns and prompt rounding constrain the score. | Use a newly registered evaluation with a calibrated independent reader and independent request groups. Preserve the existing failure. |
| Does a single swap steer Ant? | [H3 criterion unmet](independent-causal-claims.md). Neither early positive control established a positive shift. The unchanged pilot verifies identity, but gives no calibration for noisy null effects. | A new experiment could test a later horizon chosen using separate pilots. A longer hold changes both dose and feedback. |
| Do sustained edits cause changes? | [Yes, for specified interventions and goals](independent-causal-claims.md). The foot effect changes with the target. [Film doses](independent-film-levels.md) use the sampled discovery range. | Generalization to all directions, other agents or natural activation patterns requires separate evidence. |
| Can a smaller circuit preserve behavior? | [MountainCar H4a passed its engineering margins](independent-causal-claims.md). The intact rules reached the flag. Suppression had a much larger capped effect and sometimes timed out. | Equivalence in magnitude, minimality, unique mechanisms and complete Ant reconstruction remain unestablished. |

## Reconstructed transfer results

<!-- measured -->
Checked 541 file references in 20 manifests, including references shared across studies. Matched 148,556 analysis rows to 4,704 unmodified trajectories. Repeated initial observations across splits within a policy numbered 0. Targeted CPU replay covered 19,190 decisions in 82 trajectories, including two goal protocols on the same Ant bodies.

Native minus rotated prediction skill on held-out starts. Positive favors native units. Intervals are pointwise across controllers. Depth changes and symbolic alternatives are sensitivity checks.

| Transfer policy | Depth 3 | 95% interval | Depth 2 | Depth 4 | Linear | Symbolic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [car-ars](../../results/transfer/car-ars/score/summary.json) | +0.06277 | +0.05817 to +0.06734 | 0.08364 | 0.03386 | 0.00000 | 0.03465 |
| [car-ppo](../../results/transfer/car-ppo/score/summary.json) | -0.00794 | -0.01013 to -0.00586 | -0.01143 | -0.00467 | 0.00000 | -0.00769 |
| [pointmass](../../results/transfer/pointmass/score/summary.json) | +0.00378 | -0.00082 to +0.00846 | 0.03331 | -0.00823 | 0.00000 | -0.02584 |
| [swimmer](../../results/transfer/swimmer/score/summary.json) | +0.01291 | +0.01226 to +0.01358 | 0.02415 | 0.00599 | 0.00000 | 0.00832 |
| [hopper](../../results/transfer/hopper/score/summary.json) | +0.07922 | +0.07787 to +0.08055 | 0.10057 | 0.05253 | 0.00000 | 0.00607 |
| [walker](../../results/transfer/walker/score/summary.json) | +0.05669 | +0.05525 to +0.05812 | 0.05926 | 0.04785 | 0.00000 | 0.02927 |

The designated Swimmer field-name contrast was -0.44 percentage points (95% interval -0.89 to +0.01).
<!-- end-measured -->

The [calculation](../../scripts/verify_rule_reconstruction.py) checks every stored transfer tree’s leaf mass, depth and discovery-weighted mean. It recomputes native test errors from the observations and reconciles every cached basis with the [numerical results](../../results/independent/rule_reconstruction.json). The rotated fits themselves are unavailable. The verifier uses their retained errors. The test can detect aggregation errors but cannot independently recreate a missing fit without refitting.

The [HalfCheetah precedent](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=19) uses a sample-count minimum. Here each trip receives equal weight and [CART](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) uses a minimum fraction of that weight. That distinction matters for short trips. An unrestricted linear least-squares fit commutes with orthogonal output transformations, providing a useful numerical control. The original advantage reverses for MountainCar PPO. PointMass changes sign with tree depth. Neither task identifies the cause of the difference.

The [name-only diagnostic](../field-protocol.md) reconstructs the literal words and supplies signs using discovery data. The designated Swimmer estimate goes against the prediction, but its interval includes zero. A useful name alone would not demonstrate that the explanation got the direction or mechanism right.

## Validity and reproducibility

**Publication order and data leakage.** The [manifest history and sample comparisons](../../results/independent/evidence_chain.json) link each frozen file to its first commit and corresponding outcome summary. All natural-policy locks precede the summaries. The Ant, car and PointMass field lists were retrospective. For the goal-switch study the [protocol](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/5fcbb01a) predates the [joint publication of the lock and outcomes](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/06f41eb4). Its chosen directions followed prior observations. Git cannot rule out private inspection, unreported attempts or upstream training overlap. The checks found no cross-split reuse in the examined reset streams. Shared starts across arms remain paired.

**Precision and selection.** The [crossed resampling](https://arxiv.org/abs/0712.1111) is an adaptation for a ratio statistic. Its percentile interval has no exact coverage guarantee. The number of resets does not estimate variability across independently trained policies. The confirmatory decision stays with Ant H1. Later contrasts, individual plots and video rankings do not form one family with a joint error guarantee. The field comparison and prolonged interventions have their own scope and controls. The [RL design guidance](https://jmlr.org/papers/v25/23-0183.html) and [NeurIPS checklist](https://neurips.cc/public/guides/PaperChecklist) motivate these limits.

**Reward and mechanism.** Zero commands can accumulate more Ant reward by delaying termination of scoring. Original-goal hits, capped times and displacement independently constrain that interpretation. The smaller car reached the flag sooner on average with a lower return. The [controls](independent-controller-table.md) and [action-tape reconstruction](independent-causal-claims.md) expose these tradeoffs. There is no positive evidence of score manipulation in these comparisons. This does not certify training history or exclude all reward exploitation. [Activation interventions](https://arxiv.org/abs/2311.17030) can change outputs through atypical combinations of features.

**Review limits.** This is an independent reconstruction from primary records by the same research workflow. No earlier review supplied the verdicts. The replay uses the same simulator libraries, and the audit cannot certify unrelated software builds. The [film checks](independent-film-levels.md) use trajectory and media records, not an inference from the appearance of a selected video. No new training seeds, language calls, reserved experiments or parameter searches were used.

## Reproduce the review

The [paper](../paper.pdf), [summary](../summary.md), [experiment index](../experiments/experiments.md) and [interactive results](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/) incorporate the corrections. The [reproduction guide](../../docs/independent-checks.md) covers the release checks. Targeted regression tests cover [manifest and sample integrity](../../tests/test_evidence_chain.py), [rule scoring](../../tests/test_rule_reconstruction.py), [language and activation data](../../tests/test_neuron_claims.py), [controller agreement](../../tests/test_independent_replay.py), [shared goals](../../tests/test_donor_dependence.py), [causal contrasts](../../tests/test_independent_causal.py) and [abstract wording](../../tests/test_opening.py).

Use a full Git checkout with the reviewed history. Run `uv sync --frozen` and restore the [transfer archives](../../docs/transfer.md#full-trajectories) for PointMass, Swimmer, Hopper and Walker. The [CPU replay](independent-controller-replays.md) additionally requires the [original controller files and isolated reference packages](../../docs/independent-checks.md#additional-setup-for-controller-replay). Preserve the archived checkpoints and use a separate output directory for any new study.

```powershell
foreach ($key in 'pointmass', 'swimmer', 'hopper', 'walker') {
    uv run --frozen python scripts/traces.py fetch $key discovery validation test
}
uv run --frozen python scripts/verify_study.py --replay --render
uv run --frozen python -m pytest -q
```

Omit `--replay` to reuse the archived CPU pilot comparisons. The full raw transfer files are still needed to check the sampling grid. Use `uv run --frozen python run.py report` to regenerate the publication from compact records alone. The comparison scripts write only to the independent evidence and reviews. The optional report step also updates the paper, explorer and measured sections of the notebooks and README.
