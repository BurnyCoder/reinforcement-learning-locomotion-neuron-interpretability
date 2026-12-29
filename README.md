# Which neurons steer a walking agent?

Imagine a four-legged robot that must walk to a target. If a neuron lights up when the target is to its left, what does that tell us? It may help the robot steer, or it may just respond when a particular leg is bent.

We test these possibilities in [Farama's GoalReachAnt](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip). We hold the body still, change the target, and then copy a single neuron's response from the alternative goal for one decision. We measure the motor command, the subsequent path and whether the robot reaches the original goal.

The controllers have already learned from rewards. We keep their weights fixed. Across the [planned agents](reports/runs.md) we ask how much of a learned movement strategy can be described, predicted, changed and eventually reconstructed.

**[Watch Ant change its gait](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4).** Holding different neurons made Ant veer left, crouch or change the angle of a hip. A stronger intervention, twice the largest activation we saw while it was walking normally, raised a foot or tilted its torso. The foot rose while the rest of the body stayed close to the ground. Separate attempts to increase whole-body clearance or make Ant tip over [failed their tests](reports/experiments/ant-posture/experiment.md).

The target direction mattered. With targets all around Ant, the lower stance and hip change remained clear on average. The tilt weakened, and the leftward shift and foot lift became uncertain. Some edits moved several body parts at once. These [experiments](reports/ant-posture-protocol.md) show what we can change in this one trained controller. They leave open how it uses those neurons during ordinary walking.

**Holding a neuron's output for longer changed the way Ant moved.** With the goal unchanged, different edits shifted its path to the right, turned its torso counterclockwise and slowed its forward travel. [Each selected effect replicated](reports/experiments/ant-hold/experiment.md) on new starts against matched neurons and random changes of the same size. Turning and slowing often happened together. These tests used targets near a single direction. See the [design](reports/ant-clamp-protocol.md) and [independent checks](reports/reviews/18-ant-holds.md).

<!-- posture-films -->
## More Ant neurons in motion

**[Play all 8 replicated edits in one video · 82.3 seconds](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4)** · [Chapter times and frame verification](results/ant-posture/highlights.json)

The video starts with the new results, then shows the earlier rightward shift, torso rotation and slowdown. All the individual videos follow, including both failed tests.

**5 of 7 additional neurons met all their criteria** on 128 fresh starts near the original heading. The [interactive videos and plots](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#posture) also show 64 starts with targets around the full circle. Effects can overlap. A changed pose can make the task harder.

Every clip compares the **original** in teal, the **first matched random direction** in purple and **one held neuron** in orange. The line plot follows the real poses through the hold and recovery at half speed. The activation level is marked above when it is twice the observed maximum. Each film uses the start closest to the median signed change. Select any animation for its full-resolution MP4.

The table gives paired means and 95% intervals. Positive values follow the tested direction. Angles use degrees, inverted time uses percentage points (pp), and the other measures use simulator distance units. The decision also uses simultaneous lower bounds against both control groups and the applicable stability criterion.

| Movement | Neuron | Hold level | Narrow sector | Full circle | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| Leftward shift | L2 U41 | 34.775 | +1.431 [+1.296, +1.569] | +0.025 [−0.306, +0.360] | Passed |
| Foot 1 lift | L1 U165 | 24.617 above | +0.164 [+0.141, +0.187] | −0.004 [−0.048, +0.042] | Passed |
| Lower torso | L1 U229 | 26.176 | +0.224 [+0.215, +0.233] | +0.192 [+0.171, +0.214] | Passed |
| X axis up | L2 U250 | 24.203 above | +15.1° [+13.9°, +16.4°] | +5.9° [+3.3°, +8.3°] | Passed |
| Peak clearance | L2 U182 | 8.329 | −0.004 [−0.029, +0.021] | −0.034 [−0.078, +0.010] | Did not pass |
| Hip 1 negative | L2 U104 | 26.284 | +43.9° [+42.6°, +45.1°] | +39.7° [+37.0°, +42.5°] | Passed |
| Time inverted | L0 U21 | 2.601 | −1.7 pp [−3.5 pp, −0.3 pp] | −1.0 pp [−3.0 pp, +0.0 pp] | Did not pass |

### L2 U41 · Leftward shift

**Passed.** The initial goal is to the right in every camera. Follow the leftward coordinate in the trace below. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-left.mp4) · [Start 017](results/ant-posture/replicate/017.npz)

[![L2 U41 · Leftward shift. Original, matched random change and held neuron with measured trajectories.](docs/ant-left.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-left.mp4)

### L1 U165 · Foot 1 lift

**Passed.** **Above the observed range at twice the maximum.** The ring marks the distal tip, including when it passes behind the body. Compare the height of that foot with the whole-body clearance test. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-foot.mp4) · [Start 061](results/ant-posture/replicate/061.npz)

[![L1 U165 · Foot 1 lift. Original, matched random change and held neuron with measured trajectories.](docs/ant-foot.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-foot.mp4)

### L1 U229 · Lower torso

**Passed.** The trace follows the torso center. Positive change here means the body rode lower during the hold. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-crouch.mp4) · [Start 024](results/ant-posture/replicate/024.npz)

[![L1 U229 · Lower torso. Original, matched random change and held neuron with measured trajectories.](docs/ant-crouch.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-crouch.mp4)

### L2 U250 · X axis up

**Passed.** **Above the observed range at twice the maximum.** The trace measures elevation of the indicated body axis, averaged over the hold. The gold arrow follows the torso. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-lean.mp4) · [Start 107](results/ant-posture/replicate/107.npz)

[![L2 U250 · X axis up. Original, matched random change and held neuron with measured trajectories.](docs/ant-lean.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-lean.mp4)

### L2 U104 · Hip 1 negative

**Passed.** The ring tracks the joint, even when hidden. The trace shows its angle. A positive effect here means the angle became more negative. The torso also dropped. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-hip.mp4) · [Start 040](results/ant-posture/replicate/040.npz)

[![L2 U104 · Hip 1 negative. Original, matched random change and held neuron with measured trajectories.](docs/ant-hip.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-hip.mp4)

### L2 U182 · Peak clearance

**Did not pass.** The peak is measured at the lowest surface of the entire robot. Higher foot clearance by itself would not show the body leaving the ground. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-spring.mp4) · [Start 015](results/ant-posture/replicate/015.npz)

[![L2 U182 · Peak clearance. Original, matched random change and held neuron with measured trajectories.](docs/ant-spring.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-spring.mp4)

### L0 U21 · Time inverted

**Did not pass.** The trace equals one only when the torso points its local up axis below horizontal. This is a test of loss of balance. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-inversion.mp4) · [Start 000](results/ant-posture/replicate/000.npz)

[![L0 U21 · Time inverted. Original, matched random change and held neuron with measured trajectories.](docs/ant-inversion.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-inversion.mp4)

[Protocol](reports/ant-posture-protocol.md) · [Cross-effects and controls](reports/experiments/ant-posture/experiment.md) · [Audit](reports/reviews/23-ant-posture.md) · [Regenerate the films](docs/ant-posture.md)
<!-- end-posture-films -->

<!-- ant-films -->
## Watch a single neuron change the walk

Each replay starts with identical bodies and goals. **Teal** follows the original policy. **Purple** gets a random change of the same size in the same layer. **Orange** holds one neuron at its largest value seen in discovery for 2 simulated seconds. The gold arrow tracks the torso. The map shows where the Ant actually traveled. [Choose a clip and inspect each start](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#films).

Each row compares the edited Ant with its unedited twin at release. The first column of estimates covers 128 fresh starts near the positive x axis. The second uses 64 new starts with goals around the full circle. Brackets show paired 95% intervals. The last column gives the fraction reaching the goal within the limited recovery window in the first test, compared with 93.8% for the original.

| Neuron and outcome | Narrow sector | Full circle | Arrival with edit |
| --- | ---: | ---: | ---: |
| L0 U217 · Rightward shift | +0.96 units [+0.82, +1.09] | -0.02 units [-0.28, +0.23] | 95.3% |
| L3 U34 · Counterclockwise turn | +55.54° [+45.75, +68.34] | +4.37° [-11.88, +22.98] | 89.1% |
| L1 U3 · Reduced progress | +5.98 units [+5.78, +6.17] | +3.84 units [+3.38, +4.31] | 76.6% |

**Only slowing remained clear on average across the full circle.** The sideways and turning effects depend on the tested setting. These edits also change other movements. Each film follows the start closest to the median effect, even when other starts failed. Select any animation for the full-resolution video.

### L0 U217 · Rightward shift

A rightward shift relative to the original goal direction appears downward on this map. Watch the orange path drop below the original. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-sideways.mp4) · [Start 035](results/ant-hold/replicate/035.npz)

[![L0 U217 · Rightward shift. Synchronized replay of the original, random control and single-neuron hold.](docs/ant-sideways.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-sideways.mp4)

### L3 U34 · Counterclockwise turn

Compare the gold arrows at release. The body turns even as it makes less progress. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-rotation.mp4) · [Start 014](results/ant-hold/replicate/014.npz)

[![L3 U34 · Counterclockwise turn. Synchronized replay of the original, random control and single-neuron hold.](docs/ant-rotation.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-rotation.mp4)

### L1 U3 · Reduced progress

The edited Ant stays near its starting point through the hold. After release it catches up and reaches the goal in this example. [MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-delay.mp4) · [Start 071](results/ant-hold/replicate/071.npz)

[![L1 U3 · Reduced progress. Synchronized replay of the original, random control and single-neuron hold.](docs/ant-delay.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-delay.mp4)

[How to reproduce the videos](docs/ant-holds.md#replay-the-films) · [All controls and uncertainty](reports/experiments/ant-hold/experiment.md) · [What the interventions establish](reports/reviews/18-ant-holds.md)
<!-- end-ant-films -->

<!-- car-film -->
### A car that needs longer to climb the hill

Holding MountainCar ARS neuron **8** at zero changed how the car built momentum. From the same saved state the original took **84** decisions to reach the flag, the first random direction took **82**, and the edited car took **96**. The 12-decision delay is closest to the median across individual visits.

[![Three cars start together. With unit 8 suppressed the orange car reaches the flag later.](docs/car-ars.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4)

Across 127 matched starts, the average delay was **41.3 decisions** (paired 95% interval 34.4 to 48.2). After averaging both visits, 84.3% of starts showed a delay. Suppression took 29.0 decisions longer than zeroing other units and 32.1 longer than changes of the same size in random directions. All arms reached the flag. These additional controls were designed after seeing the original delay.

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4) · [Explore every matched start](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#car-movie) · [Control comparisons](reports/experiments/car-hold/experiment.md) · [Reproduce the film](docs/transfer.md#sustained-mountaincar-comparison)
<!-- end-car-film -->

<!-- point-hold -->
## Steering a point near a fixed target

PointMass tries to stay at the center. We hold one neuron at a time and measure where the mass goes. Moving away can tell us how a motor command changes even when it costs reward.

The [independent screen check](results/point-hold/audit/screen.json) recovered the frozen candidates L1 U142 and L1 U18.

Replication is pending. The initial screen selected what to test.

[Design](reports/point-hold-protocol.md) · [Results and controls](reports/experiments/point-hold/experiment.md) · [Review](reports/reviews/22-point-holds.md)
<!-- end-point-hold -->

**Short rules worked better on the original neurons.** On trips the rules had never seen, a small decision tree predicted a neuron's response better on average than it predicted a random mixture of responses from the same layer. The [primary result](reports/summary.md#h1--individual-neurons-versus-rotations) cleared the threshold we set before running the study. The advantage was largest near the inputs. In the final layer, even the original neurons were difficult to predict. The [independent review](reports/reviews/11-neuron-prediction.md) explains how one missed trip affected that score.

![Prediction skill of original neurons minus random rotations, with paired bootstrap intervals](docs/rule-effects.svg)

[Inspect the random rotations](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#fit-summary) to see how individual draws differ. Prediction tells us what a neuron responds to. The steering trials test how changing that response affects movement.

**No Ant candidate passed the original five-decision steering test.** Several rules predicted which target would make a neuron more active. Copying that activity changed the motor commands. The ant's path did not reliably shift toward the other target more than it did under the matched controls. [Compare the swaps](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#causal) with random changes of the same size, from the same pose.

The [sustained intervention study](reports/ant-clamp-protocol.md) asks what happens when we hold one response across several strides and then release it. It tests sideways motion, torso rotation and reduced progress on new starts. Each film will compare the same body, target and simulation clock across the original and manipulated runs. [Reproduction guide](docs/ant-holds.md).

**A hill-climbing neuron changed the push.** In the [smallest policy](reports/experiments/car-ars/experiment.md), a neuron responded more on the leftward pass. Swapping its value changed the command toward the one used on the opposite pass more than matched controls did. Holding that neuron at zero delayed arrival. The cars still reached the flag. The [review](reports/reviews/16-car-ars.md) also explains a case where Qwen got the direction backwards.

![Candidate displacement compared with the original path, matched peers and random directions](docs/steering-effects.svg)

**Timing mattered.** Even when we kept showing the other destination, the ant took time to turn. The early measurement was uncertain. By the later check, the new destination clearly changed its path. Every single-neuron swap still had an interval spanning zero. The [registered result and later checks](reports/summary.md#h3--paired-intervention-test) leave open whether the controller combines many neurons or uses them repeatedly. See the [independent review](reports/reviews/13-steering.md).

**The choice of comparison matters.** A rotation mixes existing neurons. Short trees did better on the originals. In a separate first-layer test we made new features from random combinations of the sensors and adjusted how often they turned on. These random features were easier for the trees to predict than the learned ones. An unrestricted linear fit scored equally well on the original neurons and rotations. See the [alternative rules](reports/summary.md#secondary-rule-comparisons), [limitations](reports/reviews/12-sensitivity.md) and [layer-by-layer explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#sensitivity).

![First-layer tree prediction improves over rotations and falls short of frequency-matched random rectified features](docs/feature-controls.svg)

The [progress ledger](reports/progress.md) separates saved descriptions, tests and controls. Its completion counts and hardware measurements are regenerated from experiment records. The [local monitor](http://127.0.0.1:18436/) shows live progress during inference.

**Other agents.** The [policy selector](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#transfer) shows each pretrained controller, the observations it receives, its hidden layers and the stage it has reached. The [transfer guide](docs/transfer.md) explains how to replay the same study when the destination is fixed or the objective is forward motion. A change toward the other state's motor command has different units from a change in Ant's travel direction. We keep the results separate.

On the [first hill-climbing policy](reports/experiments/car-ars/experiment.md), play the first pilot trip to see the car build momentum. The plot follows the original policy, no push and random pushes from the same start. Choose a neuron to compare its activity with a fitted rule. The [velocity check](reports/experiments/car-ars/direction.md) describes how to test a specific language prediction when the sign appears wrong.

The [Ant discovery lock](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/tree/ant-lock-v1) passed [a clean replay](results/ant-sb3/audit/lock.json) before the held-out trials. The [reproduction guide](docs/protocol.md#reader-verification) also covers a separate check of how grouping questions affects the local language evaluator.

The [source inventory](reports/controller-sources.md) gives the measured layer sizes, training metadata and original publishers’ evaluation returns for the later agents. These source results are separate from our replays. The [transfer setup](docs/transfer.md) reproduces the simulator checks and explains how we test each controller against the saved library version.

The [transfer design](reports/transfer-protocol.md) tests fixed goals and forward movement with pairs of actual observations. For example, a mountain car can return to almost the same position while travelling in the opposite direction. We can transfer a response between those visits and test the resulting push.

**Ant follows the requested destination.** In the [held-out comparison](reports/summary.md#locked-goal-reaching-check) the original controller reached almost every target. Giving it another goal from the same set sharply reduced arrivals at the scored target. Sending no motor commands earned a higher cumulative reward because unsuccessful episodes lasted longer and the environment rewards survival. The [trial review](reports/reviews/09-goal-use.md) explains the distinction.

![Fraction reaching the scored goal by each decision on matched held-out starts](docs/first-hits.svg)

[Scrub through the arrivals](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#pilot) to see how quickly successes accumulate. Each panel keeps all starts in the denominator, even after a timeout.

**Explore the explanations.** The [neuron browser](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#inventory) pairs each native Ant unit’s mathematical rule with its local Qwen 3.5 description. The [frozen inventory](results/ant-sb3/language/frozen.json) also includes the comparison panel, and the [audit](results/ant-sb3/audit/writer-complete.json) verifies the discovery prompts. A readable description can still predict the wrong response. The separate Gemma 4 test measures that risk.

**The first language check failed.** In [calibration](results/ant-sb3/audit/calibration.json), Gemma 4 performed near chance when given even a correct rule. Reversing the rule rarely changed its choices. With no description, it always returned the same alternating sequence. The [registered language result](reports/preregistration.md#h2--do-words-predict-activity) must therefore remain inconclusive. This leaves the accuracy of Qwen’s descriptions unresolved. The numerical and intervention tests use their own evidence.

Asking [one question per prompt](reports/experiments/ant/reader-diagnostic.md) made the reader more responsive to the rule. Its [overall accuracy](results/ant-single/audit/calibration.json) still fell short. The [paired breakdown](reports/progress.md) shows where this change helped and where it hurt.

**Gemma usually gave the same answers without the description.** On the unseen pairs, Gemma almost always alternated A and B. The [observed gain over shuffling](reports/summary.md#h2--blind-description-test) was very small and its interval included zero. Even with the most favorable possible answer key, the observed choices could have produced only a small gain. The [reader review](reports/reviews/15-ant-language.md) explains why this leaves Qwen’s descriptions unresolved.

![Fraction choosing A versus the observed response order on each common pair](docs/reader-patterns.svg)

[Inspect the actual questions](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#reader) for any Ant neuron or rotation control. Each teal bar shows how often Gemma picked A across targets. The orange marks show how often A actually had the larger response, counting ties as half. Different columns have different observations. The repeated choices alone cannot explain why the reader responded that way.

![The first Ant neuron in the explorer with Qwen’s rule, all common answers and a tied pair](docs/reader.png)

[Download GoalReachAnt from Hugging Face](https://huggingface.co/BurnyCoder/GoalReachAnt) for the original Stable-Baselines3 archive, a deterministic SafeTensors export and a runnable example. [Source and verification](docs/reference.md#model-mirror) explain how these relate to the training wrapper.

**We checked the controller against Farama.** The original NumPy implementation slightly changed some commands. We corrected it and retired those traces from the main study. The corrected actor reproduced every tested motor value and hidden response in Stable-Baselines3. Its motion and rewards matched Farama through arrival or timeout. See the [measured comparison](reports/summary.md), [rerun instructions](docs/reference.md), [original data](results/ant/) and [amendment](reports/amendment-01.md).

![Recorded pilot trajectory in MuJoCo with the goal, path and distance](docs/ant.gif)

The animation reconstructs the [first recorded trip](results/ant-sb3/pilot/trips/0000-actor.json) at half speed. The gold sphere marks the destination. The top view shows the arrival radius. The final pose precedes the last action, whose outcome is shown separately.

![Recorded pilot timeout with the trajectory and goal shown at five times normal speed](docs/miss.gif)

The [missed destination](results/ant-sb3/pilot/trips/0019-actor.json) is also a real trajectory. The controller registered an unhealthy state and never reached its goal before the cap. The same miss occurred in the [original Farama environment](results/reference/comparison-0.29.0.json) with the study's separate body and goal seeds. The different playback speeds are labeled.

![Every paired pilot start for the original actor, shuffled goals, random actions and zero actions](docs/paired-pilot.svg)

Each column has the same initial pose and scored destination across conditions. A diamond means the body started inside the arrival radius. The zero-action controller earns its only hit there. The [chart generator](src/publication/opening.py) checks the initial distances, seed pairs and arrival rates against the [raw records](results/ant-sb3/pilot/trips/).

**Study record** · [Live explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/) · [Generated findings](reports/summary.md) · [Paper](reports/paper.pdf) · [Preregistration](reports/preregistration.md) · [Design review](reports/reviews/01-design.md) · [Progress](reports/progress.md) · [Hugging Face collection](https://huggingface.co/collections/BurnyCoder/locomotion-neuron-interpretability-6b33b844d785d4a0848371bf)

![Ant pilot, first-hit comparison, controller and trace](docs/overview.png)

[Full research poster with one recorded intervention](docs/poster.png) · [Local inference guide](docs/protocol.md)

![The two ways of changing the goal initially move the ant away from it relative to the original path](docs/goal-response-discovery.png)

In the [exploratory comparison](reports/experiments/ant/diagnostics.md), both goal changes initially moved the ant less toward the alternative than its original path did. A few decisions later, copying the entire alternative response for one action produced a more positive average shift than keeping the new goal. The individual intervals at the endpoint both include zero. [Inspect the paired difference](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#response) before interpreting this as evidence about steering.

The [longer follow-up](reports/experiments/ant/recovery.md) checks whether an edit changes the motor command, subsequent speed and orientation, or the chance of arrival. Each intervention has a separate comparison with other neurons from its layer.

## Reproduce the Ant pilot

The [corrected pilot](reports/summary.md) is complete. Ant usually found the real destination and rarely found it after the goal was shuffled. The [paired replay](results/ant-sb3/steering/pilot/summary.json) recovered the expected next action after swapping the entire hidden layer. Initial movement did not consistently follow the donor, so no neuron has earned a steering label. [Raw trips](results/ant-sb3/pilot/trips/) include the missed target and the start already inside the goal.

The [neuron explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#inventory) combines fitted rules, discovery swaps, held-out effects and local language descriptions. A positive shift means the edited ant moved farther along the direction from the original target to the alternative than the original ant did. Selection used discovery only. The [held-out test](results/ant-sb3/steering/test/summary.json) used new starts and the frozen peer groups.

![The two positive controls at the original endpoint on new paired starts](docs/goal-response-test.png)

![A corrected fitted rule, the unverified local Qwen explanation and an exploratory displacement](docs/qwen.png)

The tree predicts the raw response. Qwen sees values measured relative to the neuron's average on discovery trips. Below-average responses appear negative in the language prompt. A fluent explanation can still be wrong. [Gemma's blinded prediction test](reports/summary.md#h2--blind-description-test) was inconclusive.

[Archived interface example from the retired engineering run](docs/neuron.png)

Install [uv](https://docs.astral.sh/uv/), clone the repository and run the following from the root. The first pilot downloads the pinned Farama checkpoint and validates its digest. No training or hosted language service is required.

```powershell
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen python run.py pilot
uv run --frozen python run.py steer-pilot
uv run --frozen python run.py report --movie
```

In another terminal, `uv run --frozen python scripts/dashboard.py` serves the [local monitor](http://127.0.0.1:18436/). The [reproduction guide](docs/protocol.md) explains the separate Qwen 3.5 and Gemma 4 stages, split controls, validation and resumption. Use [the experiment index](reports/experiments/experiments.md) to follow the evidence. No example in the engineering pilot is part of the final statistical comparison.

## What would count as evidence?

| Test | Comparison | Evidence against the proposed explanation |
| --- | --- | --- |
| H1 · Physical rules, primary | Predict hidden activity using short decision trees for neurons and random mixtures of the same layer | Mixtures predict equally well or better |
| H2 · Descriptions | Local Qwen 3.5 writes descriptions. Gemma 4 uses them to predict which observation produces a stronger response. | Shuffling descriptions makes little difference or calibration fails |
| H3 · Steering | A one-decision swap versus no change, other neurons and perturbations of equal magnitude | Only the commanded force changes or random changes do as much |
| H4 · Reconstruction | Replace neurons and connected groups with simple rules | The rules cannot reproduce task performance or responses to interventions |

## What the controller sees

```mermaid
flowchart LR
  state["Body pose and velocity"] --> actor["Frozen actor"]
  goal["Goal offset in world coordinates"] --> actor
  actor --> h["Four hidden layers of 256 neurons"]
  h --> a["Eight motor commands"]
  a --> body["MuJoCo physics"]
  body --> state
  body --> goal
  h --> rules["Predict each neuron on new trips"]
  alt["Other goal, same pose"] -. "One value, one step" .-> h
```

The [training code](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py#L27-L54) gives the architecture and reward settings. The [environment](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L85-L154) replaces a reached destination immediately. We record first arrival against the original goal within the training radius of 0.20. No external path planner chooses waypoints.

## Run order

| Order | Published policies | Task |
| --- | --- | --- |
| First | GoalReachAnt | Vary the destination from the same starting state |
| Next | MountainCar with reward-based search, then PPO | Build momentum to reach a hilltop |
| Then | PointMass, Swimmer and Hopper | Reach a fixed point, swim forward and hop forward |
| Last | BipedalWalker | Walk to a finish line |

The [run matrix](reports/runs.md) links the weights and gives the layers, interventions, budgets and recovery checks. Begin circuit reconstruction after the neuron studies, starting with the smallest MountainCar controller. Results from one trained controller cannot measure variation across training seeds.

<!-- run-record -->
| Controller | Stage | Neurons | Qwen | Gemma | Tree gap | Language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GoalReachAnt](reports/experiments/ant/experiment.md) | Neuron study complete | 1,024 | 2,048 | 2,048 | +0.0599 | inconclusive |
| [MountainCar ARS](reports/experiments/car-ars/experiment.md) | Neuron study complete | 16 | 32 | 32 | +0.0628 | inconclusive |
| [MountainCar PPO](reports/experiments/car-ppo/experiment.md) | Neuron study complete | 128 | 256 | 256 | -0.0079 | inconclusive |
| [PointMass](reports/experiments/pointmass/experiment.md) | Held-out comparisons | 500 | 1,000 | 0 | — | inconclusive |
| Swimmer | Awaiting pilot | 128 | 0 | 0 | — | — |
| Hopper | Awaiting pilot | 512 | 0 | 0 | — | — |
| BipedalWalker | Awaiting pilot | 128 | 0 | 0 | — | — |

Qwen counts saved descriptions and Gemma counts completed question panels, including the rotated controls and failed attempts. The tree gap is test prediction skill for neurons minus skill for rotations. A dash means no estimate. An inconclusive language result can follow from reader calibration alone. Completing a test does not imply support for its hypothesis.

![Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.](docs/policies.svg)

Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.
<!-- end-run-record -->

## Prior work and replication

The [Goodfire study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) and [companion essay](https://already-clean.goodfire.com/) motivate studying the network's own neurons. [Network Dissection](https://openaccess.thecvf.com/content_cvpr_2017/papers/Bau_Network_Dissection_Quantifying_CVPR_2017_paper.pdf#page=5) motivates rotations. [Wang et al.](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=18) and [Rush et al.](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full) provide precedents for interpretable rules and interventions in locomotion.

Read the [literature review](reports/literature-review.md), [current methods](reports/state-of-the-art-review.md), [standardized methods](reports/standardized-methods-review.md) and [project plan](reports/plan.md).

## Research milestones

The [implementation review](reports/reviews/02-code.md) records issues found before running the policy. The [Hub archive](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) mirrors versioned study files. Maintainers can reproduce a release from a merged main branch with `uv run python scripts/release.py` and an authenticated Hugging Face CLI.

- [x] Publish the protocol and implement the first Ant experiment.
- [x] Verify the corrected actor against Farama, test perturbations and run the local Qwen engineering pilot.
- [x] Recompute discovery and validation after the [numerical correction](reports/amendment-01.md).
- [x] Finish Qwen descriptions and test the independent local Gemma reader on known rules. Calibration failed.
- [x] Freeze Ant discovery and verify the complete matched goal-use test.
- [x] Complete the locked Ant neuron comparisons and sensitivity tests.
- [ ] Evaluate the six remaining controllers individually.
- [ ] Test interpretable circuit replacements, starting with MountainCar.
