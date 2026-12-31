// The opening and findings are generated from the same immutable snapshot.
#import "opening.typ": measured, arrivals
#let title = "Which neurons steer a walking agent?"
#let project = "https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/"
#let author = "Libor “Burny” Burian"
#let revision = "31 December 2026"
#let farama = "https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/"
#let ink = rgb("#172c40")
#let teal = rgb("#00655d")
#let clay = rgb("#9d3e1a")
#let pale = rgb("#e7f3f1")
#let rule = rgb("#c4d2d7")
#set document(title: title, author: author)
#set page(
  paper: "us-letter", margin: (x: 1.08in, top: 0.94in, bottom: 0.96in),
  header: context if counter(page).get().first() > 1 {
    text(size: 8pt, fill: teal, smallcaps[Hypercurious Lab]) + h(1fr) + text(size: 8pt, title)
  },
  footer: context [
    #line(length: 100%, stroke: 0.45pt + rule)
    #text(size: 8pt, fill: ink)[Locomotion and neural computation #h(1fr) #revision #h(1fr) #counter(page).display("1")]
  ],
)
#set text(size: 10.5pt, fill: ink, lang: "en")
#set par(justify: true, leading: 0.56em, spacing: 0.76em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 13pt, below: 6pt)[
  #text(size: 14pt, weight: "bold", fill: ink)[#counter(heading).display() #h(5pt) #it.body]
]
#show link: set text(fill: teal)
#let caption(body) = block(above: 5pt, below: 9pt)[
  #set text(size: 9pt)
  #set par(justify: false, leading: 0.4em)
  #body
]
#let node(name, detail, shade: pale) = block(width: 100%, inset: 6pt, fill: shade, radius: 3pt)[
  #set par(justify: false, leading: 0.45em)
  #align(center)[#text(size: 9pt, weight: "bold", name) \ #text(size: 8.5pt, detail)]
]
#let arrow = text(size: 13pt, fill: teal)[→]

// Page one connects the physical question to the exact controller under study.
#line(length: 100%, stroke: 1.9pt + ink)
#align(center)[
  #text(size: 22pt, weight: "bold", title) \
  #v(3pt)
  #text(size: 12pt, fill: teal)[A preregistered study of a goal-directed locomotion policy] \
  #v(7pt)
  #strong(author) #h(9pt) Hypercurious Lab \
  #link("mailto:burian.lib@gmail.com")[#text("burian.lib@gmail.com")] #h(9pt) #revision
]
#line(length: 100%, stroke: 0.7pt + ink)
#block(inset: (x: 18pt, y: 3pt))[
  #align(center)[*Abstract*]
  A neuron that becomes active as an animal walks left could reflect a bent leg, the location of a target, or a command that helps the animal steer. We study GoalReachAnt, a simulated quadruped trained through reinforcement learning. Our primary test asks whether shallow decision trees predict neurons more accurately than random mixtures of their activity. A separate language model tests written descriptions on new observations. To assess causality, we vary the goal from an identical pose and transfer a single response between conditions. We measure the motor command, subsequent displacement and arrival separately. #measured
]

= Motivation and related work

The same pose can occur on trips toward different destinations. By changing the goal while holding the pose fixed, we can isolate how the policy responds to the new instruction. By changing just one internal value while keeping the original goal, we can ask which part of that response the agent uses.

#link("https://www.goodfire.com/research/neurons-as-an-interpretable-basis")[Tigges et al.] tested neuron descriptions and replacements in language models. #link("https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=19")[Wang et al.] fit shallow trees to hidden units in locomotion controllers. #link("https://doi.org/10.3389/frobt.2024.1324404")[Rush et al.] studied how neural ablations affect recovery in a quadruped. Our proposed contribution is to link prediction, intervention and later reconstruction for the same units, tracking what each line of evidence permits us to claim.

= Frozen policy and task

We use #link(farama + "GoalReachAnt_model.zip")[Farama’s frozen actor] on open ground without the maze planner. The #link(farama + "train_ant.py")[training script] uses #link("https://proceedings.mlr.press/v80/haarnoja18b.html")[Soft Actor-Critic]. The #link(farama + "reach_goal_ant.py")[reward] combines velocity toward the target, a control cost and a #link(project + "reports/reviews/independent-controller-replays.md")[fixed bonus per step], even on unhealthy steps. We study all 1,024 outputs after rectification (ReLU), which sets negative inputs to zero.

#grid(columns: (1fr, 17pt, 1fr, 17pt, 1fr, 17pt, 1fr), align: center + horizon,
  node("Observation", "27 body values and 2 goal offsets"), arrow,
  node("Frozen actor", "4 layers of 256 ReLU units"), arrow,
  node("Motor command", "8 means bounded by tanh"), arrow,
  node("MuJoCo", "Advance body and update offsets", shade: rgb("#eaf0f9")),
)
#caption[*Figure 1.* A decision in the closed loop. The next observation depends on the action just taken. The #link(farama + "reach_goal_ant.py#L110-L118")[goal offsets] point from the body to the target in world coordinates.]

#pagebreak()
= Sampling and independent evaluation

#if arrivals != none [
  #block(width: 100%, breakable: false)[
    #arrivals
    #caption[*Figure 2.* Each column shares one initial state and one scored destination. A diamond marks an arrival before the first action. The #link("https://huggingface.co/BurnyCoder/GoalReachAnt")[downloadable actor] includes both an arrival and a timeout from this pilot. The locked test uses different starts.]
  ]
]

Keep all frames, goal variants and edited replays of a starting state in the same split. Use separate random streams for body and goal after checking the original #link(farama + "reach_goal_ant.py#L85-L118")[reset implementation]. Draw the natural goal uniformly in angle and uniformly in radius up to 10 from the world origin. The steering experiment uses a separate paired geometry.

#block[
  #set text(size: 9.5pt)
  #set par(justify: false)
  #table(
    columns: (1.1fr, 0.45fr, 2.5fr), inset: 4.5pt, stroke: 0.4pt + rule,
    fill: (_, y) => if y == 0 { pale },
    table.header([*Split*], [*Starts*], [*Permitted use*]),
    [Pilot], [32], [Check replay, competence, memory and throughput.],
    [Discovery], [256], [Fit rules, write descriptions and select candidates.],
    [Validation], [128], [Select secondary settings and calibrate the reader.],
    [Neuron test], [256], [Score the frozen rules and written explanations.],
    [Steering test], [128], [Measure paired effects in both directions.],
    [Circuit test], [256], [Evaluate replacements after circuit selection.],
  )
]
#caption[*Table 1.* Planned independent Ant starts. Repeated frames, hidden units and alternative goals do not increase the number of independently trained controllers.]

*First arrival.* The original environment may replace the target immediately on arrival. Retain the initial target and count the first distance at or below 0.20, following the #link(farama + "train_ant.py#L27-L35")[training setting]. Cap misses at 1,000 decisions. Keep time-zero hits and score their initial observation. Compare with zero actions, random legal actions and a policy following a shuffled target. Evidence of reliable goal use requires the lower paired 95% bound for the hit-rate gain over shuffled goals to exceed zero.

= H1 · Are individual neurons easier to predict?

For each layer, center and scale varying responses using discovery data to obtain $z$. Track constant responses separately. Compare the original basis with 32 independent #link("https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ortho_group.html")[uniform orthogonal transformations] $Q$ per layer. Inverting each transformation before continuing through the network must preserve its action, adapting the change of basis in #link("https://arxiv.org/pdf/1704.05796#page=5")[Bau et al.] to standardized responses.

Use the 29 current inputs $x$ to predict each coordinate of $Q z$ with a separate depth-three regression tree. Each leaf must contain at least 1% of discovery weight. Let $f_Q$ collect these predictions. Let $A$ average first over up to 32 evenly spaced observations per trip, then equally over trips. For layer $l$ and identity $I$, define

$ S_l(Q) = 1 - frac(A[norm(Q z - f_Q(x))^2], A[norm(z)^2]), quad
  Delta = frac(1,4) sum_(l=0)^3 (S_l(I) - frac(1,32) sum_(r=1)^32 S_l(Q_(l r))). $

Orthogonality preserves the denominator. The #link(project + "src/locomotion/rules.py#L141-L155")[numerical inversion check] tests the first rotation on the first 32 discovery observations per layer. A shared tree could make split gains invariant to rotation, so each output chooses its own splits. Retain negative scores and flag undefined denominators. A signed permutation should preserve the pooled score.

For the sole primary comparison, resample whole test starts and rotation draws separately in 10,000 paired replicates, recomputing ratios each time. This adapts #link("https://arxiv.org/abs/0712.1111")[Owen’s crossed resampling]. A 95% percentile interval entirely above zero supports a native advantage. An upper endpoint at or below zero contradicts it. Otherwise the result remains uncertain. Report whether the lower bound also exceeds 0.02. Intervals condition on the fitted rules and checkpoint.

= H2 · Can a reader use the written explanation?

Each comparison concerns the controller’s response to two observations. The #link(project + "src/locomotion/rules.py#L244-L267")[Ant sampling code] includes the initial observation for trips already at the target. In that case the study records a response without applying a motor command.

Local #link("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF")[Qwen 3.5] receives four examples each of high, middle and low activity on discovery trips. It writes one description for each neuron and each matched direction from the first rotation. Freeze these descriptions before a separate local #link("https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf")[Gemma 4] sees pairs of new observations. Its task is to predict the stronger response without seeing the weights, recorded values or correct answers.

Use 32 common pairs across 64 distinct starts. Score valid ties as half credit and invalid predictions as failures. Estimate the gain over 100 reassignments of predictions within layer and target type. Resample pairs with all corresponding predictions. Eight decisions share a reply, so dependence within a reply can make these intervals too narrow. Report rare activations separately. This adapts #link("https://openai.com/index/language-models-can-explain-neurons-in-language-models/")[automated neuron explanations] to the physical setting.

Check 128 balanced synthetic pairs using known rules, motivated by #link("https://proceedings.mlr.press/v267/oikarinen25a.html")[Oikarinen et al.] Require at least 80% accuracy with exact descriptions, a gain of at least ten percentage points over flawed descriptions, and 40–60% without a description. Failed calibration leaves the language test inconclusive.

= H3 · Does one response influence steering?

At starting position $p_0$, take a uniformly oriented horizontal unit vector $e$ and its perpendicular $n$. The two goals are $p_0 + 5 (e ± n) / sqrt(2)$. They are five units away and at right angles. The alternative goal supplies a donor response, while the original goal remains the destination of the edited run.

#block(width: 100%, inset: 8pt, stroke: 0.5pt + rule, radius: 3pt)[
  #grid(columns: (1fr, 16pt, 1.25fr, 16pt, 1fr), rows: auto, row-gutter: 3pt,
    align: center + horizon,
    node("Donor goal", "Same body state", shade: rgb("#fceee4")), arrow,
    node("Read one neuron", "Save its response", shade: rgb("#fceee4")), [], [],
    [], [], text(size: 9pt, fill: clay)[↓  Copy one value], [], [],
    node("Original goal", "Restore the state"), arrow,
    node("Edited decision", "Replace only this response"), arrow,
    node("Edited position", "Resume original policy"),
    node("Original goal", "Restore the state"), arrow,
    node("Reference decision", "Keep all responses intact"), arrow,
    node("Reference position", "Use original policy"),
  )
]
#caption[*Figure #if arrivals != none [3] else [2].* Intervention design. Both lower branches keep the same target. Repeat with the roles reversed. The diagram depicts the planned manipulation without assuming which way the body moves.]

Let $u$ point from the recipient goal to the donor goal with unit length. Score the signed shift $d_5 = (p_(5,"edited") - p_(5,"reference")) dot u$ after five decisions. Average the two directions within a start. Retain zero differences. Verify identical self-swaps and require a whole-layer swap to reproduce the donor action within $10^(-6)$. A sustained goal change tests responsiveness. A whole-layer pulse checks sensitivity at this short horizon.

Screen every unit. On 32 discovery starts select at most one positive candidate per layer by mean shift. Freeze candidates and controls before testing. On new starts require an advantage over shuffled tree assignments in predicting the sign of the activation change. Also require positive displacement and gains over eight matched peers and eight random perturbations of equal length. For each contrast, use the lower 0.05/16 quantile of 10,000 paired bootstrap means. This approximate simultaneous procedure accounts for all four layers. Report the full map as exploratory. Record recovery at 25 decisions, falls and first arrival separately for candidates and matched controls.

#pagebreak()
= Ant results

// Start automatic captions after the manually composed diagrams above.
// https://typst.app/docs/reference/model/figure/#parameters-kind
#counter(figure.where(kind: image)).update(if arrivals != none { 3 } else { 2 })
#include "findings.typ"

#set par(leading: 0.47em, spacing: 0.61em)
= Checking the language measurement

The #link(project + "reports/experiments/ant/reader-diagnostic.md")[single-pair diagnostic] was designed after observing the failed calibration. It kept the validation examples and rules fixed and reduced the number of comparisons per request. This changes their position in the prompt as well as the available context. We preserve the original batched procedure for all registered estimates. The diagnostic uses validation examples only.

*How informative could the contrast be?* The following #link(project + "reports/experiments/ant/reader-display.md")[exploratory calculation] was specified during blinded inference. Let $p$ equal $+1$ for answer A, $-1$ for B and zero for invalid. Let $t$ encode the true ordering with the same signs, using zero for a tie. The score for each decision is $(abs(p) + t p)/2$. The average of $abs(p)$ is unchanged by reassigning the predictions in a layer. Write $m$ for the average signed prediction at each target and pair under the same permutations, and $E$ for the empirical average within one basis. The gain over shuffling therefore satisfies

$ g = 1/2 E[t(p-m)], quad abs(g) <= 1/2 E[abs(p-m)]. $

The right side depends only on the responses and assignments. Identical predictions within each layer force the contrast to zero for every possible answer key. Pair content changes with position, so we cannot attribute repeated choices to position without a separate intervention. #link("https://aclanthology.org/2025.ijcnlp-long.18/")[Shi et al.] investigate how order can influence language-model judgments in a different setting.

= Transfer design

The #link(project + "reports/transfer-protocol.md")[transfer protocol] was written during the Ant run and before the first transfer evaluation. The #link(project + "reports/controller-sources.md")[source inventory] gives the training metadata and exact releases. We use both an ARS and a PPO policy on #link("https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py")[MountainCar], a DDPG policy on #link("https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py")[PointMass] and PPO policies on Swimmer, Hopper and BipedalWalker. All actor and language weights remain fixed. A proxy rule is fitted independently of the policy.

For each agent we compare every pilot decision against the corresponding policy library, including the hidden outputs, before measuring the zero and random controls on those starts. We use the archived observation statistics and append the remaining fraction of the episode for Swimmer. PointMass uses the easy Control Suite task. The original wrapper is uncertain. Swimmer and Hopper use legacy assets with newer MuJoCo drivers. A valid action comparison cannot establish that the original simulator builds have identical dynamics. See the #link(project + "docs/transfer.md")[compatibility and replay checks].

The numerical comparison uses the same sampling cap, rule budgets and layer weighting as the Ant study, with equal weighting over each agent’s actual number of layers. For the written comparison, each target receives its own description based on the sampled discovery frames. The reader draws from the capped observation sample on new trips for these policies, whereas the Ant reader samples the full pre-action trace. These descriptive comparisons are conditional on the policy and sampling scheme.

*Changing the command.* On the first scheduled discovery and held-out trips, select a pair of observations from the same unedited trip. The #link(project + "src/transfer/matching.py")[matching rule] seeks similar positions and different velocities or contact states. It uses no edited outcome. Episodes without a match stay in the coverage denominator. For the walker only early states are eligible. Let $a$ and $b$ be the original recipient and donor commands after bounding, and $c$ the new recipient command. The primary transfer intervention measurement is

$ ((c-a) dot (b-a)) / norm(b-a), $

set to zero when the two original commands coincide. Replace one response for one decision and run the recipient onward in the simulator. Both directions count equally. Select the largest positive mean projection per layer in discovery. Compare each selected unit with matched units and equal-length random changes on new starts. Also run pulse and sustained clamps at zero and the discovery mean. We report paired, pointwise intervals by reset. A positive projection can coexist with a #link(project + "reports/reviews/independent-causal-claims.md")[larger distance to the donor command]. This projection and Ant’s displacement have different units.

= H4 · Can a simpler circuit reproduce the behavior?

We began with the shallow MountainCar controller after the neuron studies. The #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/423ba69f/reports/ars-circuit-protocol.md")[design] fixed a search over expressions and trees. Each hidden response had a separate validation tolerance. An independent #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/e9624a1e")[selection record] fixed the complete controller and comparison arms before the assessment. Both interception of an incoming contribution and suppression of the receiver are meaningful in a shallow controller. Communication between hidden layers remains a separate question for the deeper policies.

We weighted each discovery trip equally. To assess arrival at a ceiling, we subtracted an exact upper binomial limit on losses from the corresponding lower limit on gains. Splitting the error budget between them gives a conservative paired bound even when every trip succeeds. We resampled whole starts for the other bounds and kept both visits together. The #link("https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/reports/standardized-methods-review.md#paired-decisions-at-a-ceiling")[methods note] explains the confidence construction. Every criterion had to pass on validation and on new starts. A matched direction does not require the effect to be equally large.

Fit constant, linear, tree and #link("https://arxiv.org/abs/2305.01582")[symbolic] rules. Limit symbolic expressions to 15 nodes using addition, subtraction, multiplication and absolute value. Replace single units, groups and layers. Record each retained weight and rule size. Compare against random replacements and direct prediction of the action under an equal complexity budget. Choose on validation data before opening the circuit test.

On shared inputs, require an upper 95% bound below 5% of action range for normalized mean absolute error. On fresh trips, require a lower bound above −5 percentage points for the change in arrival rate. For forward travel require a positive original speed and a lower bound above zero for the new mean speed minus 95% of the original mean. These are study tolerances. An internal mechanism claim additionally requires preservation of the corresponding intervention effect, following #link("https://proceedings.neurips.cc/paper_files/paper/2021/file/4f5c422f4d49a5a807eda27434231040-Paper.pdf")[Geiger et al.]

= Discussion and limitations

The original coordinates had a prediction advantage under the fixed rule budget. The gap was largest at the input side of the network and small near the motors. This depth pattern is descriptive. In the last layer, the single missed trip supplied over half of the baseline squared error despite equal averaging across trips. The pooled score weights large deviations from the discovery mean strongly. The separate deletion analysis shows that retaining or dropping any one start preserves the direction of the overall result.

Withholding goal offsets from the predictor reduced average skill. The native advantage persisted with several tree depths and short formulas, and vanished under an unrestricted linear predictor as expected from orthogonal invariance. A second first-layer control reverses the ordering. Random rectified features with similar discovery activation frequencies were easier to predict than the trained neurons. Raw features have different units, so isotropic draws in the original coordinates can concentrate sensitivity on variables with large scales. This comparison changes the functions themselves. These tests do not establish that learning makes units simpler.

The language reader failed on known comparisons independently of the mathematical rules. Even clear prose and valid response formats provide no substitute for that check.

For several candidates, a fixed tree predicted which destination produced the larger response. Swapping the response changed the bounded motor command. No candidate reliably shifted displacement in the predicted direction relative to both controls. Even a sustained change in destination had an uncertain effect at the registered early horizon. At the recovery horizon the sustained change produced a clear shift, while the pointwise intervals for each individual swap still included zero. This leaves slower or distributed control possible.

The #link(project + "reports/ant-clamp-protocol.md")[sustained intervention follow-up] asks a different question. Following #link("https://proceedings.neurips.cc/paper_files/paper/2022/file/3a02da3fdfd592d9a5273101c3546611-Paper-Conference.pdf")[Li et al.], we maintain an internal response over multiple actions. We screened individual units directly and froze the selections before replication. A shift in the path, a change in torso angle and a loss of progress were reproducible in the original goal sector. The last two often co-occurred. With more varied goals only lost progress remained clear on average. These results establish context-dependent effects of imposed activity, leaving the normal role of each response open.

A genuine donor value can occur in an unusual combination with other activations. #link("https://arxiv.org/abs/2311.17030")[Makelov et al.] show why a successful swap alone can misidentify a mechanism. The random perturbations often produced negative values after rectification. They test sensitivity to disruption. Comparisons with matched neurons preserve the range of an individual donor response but do not guarantee a natural joint state.

The primary claim concerns one frozen Ant. Additional tests on MountainCar, PointMass, Swimmer, Hopper and BipedalWalker probe transfer. These agents differ in sensors, bodies, training procedures and rewards. Comparing them cannot isolate the cause of a difference in interpretability.

= Reproducibility and conclusion

The #link(project + "reports/reviews/cpu-release.md")[CPU verification] separates fixed-input action checks from short edited trajectories. The #link(project + "reports/reviews/reader-evidence.md")[reader analysis] checks printed inputs against labels and keeps the original scores. The #link(project + "reports/reviews/hold-evidence.md")[illustration check] identifies ties where the archived movie shows the later reset. The paired estimates use the full panels.

The #link(project + "reports/reviews/independent-review.md")[independent reconstruction] checked sampled observations against full trajectories, recomputed native tree errors and tested selected controllers on CPU. It reused archived rotation losses because the fitted rotated trees were not saved. A #link(project + "reports/reviews/independent-controller-table.md")[sensitivity bound] allowing for shared goals retained the direction of the arrival advantage. The #link(project + "reports/reviews/independent-film-levels.md")[film comparison] found peaks between sampled frames. Maximum hold levels refer to the discovery sample. Both doubled holds still exceeded the corresponding full discovery peaks.

The preregistration specifies split membership, matching, decision thresholds and failure handling. The #link("https://huggingface.co/collections/BurnyCoder/locomotion-neuron-interpretability-6b33b844d785d4a0848371bf")[project collection] identifies release artifacts. Prediction, steering and reconstruction each answer a different question. A neuron may be easy to describe while changing it has little observable effect on reaching the destination.

#block(above: 10pt, stroke: (top: 0.5pt + rule), inset: (top: 7pt))[
  #text(size: 9pt)[*AI statement.* Codex wrote this codebase and paper. A human provided the exact specification that Codex executed. Human cleanup and rewriting are in progress.]
]
