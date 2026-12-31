# Which neurons steer a walking agent?

Imagine a four-legged robot that must walk to a target. If a neuron lights up when the target is to its left, what does that tell us? It may help the robot steer, or it may just respond when a particular leg is bent.

We test these possibilities in [Farama's GoalReachAnt](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/GoalReachAnt_model.zip). We hold the body still, change the target, and then copy a single neuron's response from the alternative goal for one decision. We measure the motor command, the subsequent path and whether the robot reaches the original goal.

The controllers have already learned from rewards. We keep their weights fixed. Across the [planned agents](reports/runs.md) we ask how much of a learned movement strategy can be described, predicted, changed and eventually reconstructed.

**What held up under independent checks?** On this Ant, short decision trees predicted the original neurons better in aggregate than random mixtures. The advantage persisted when we omitted each start or layer in turn. [Random first-layer features](reports/reviews/secondary-evidence.md) were easier to predict than the learned ones, so the comparison depends on the baseline. The [language reader](reports/reviews/reader-evidence.md) failed its known-answer checks on every controller. No candidate passed the original short steering test, and even changing the whole goal gave an uncertain early shift. The longer holds below test a different question.

The [release audit](reports/reviews/cpu-release.md) found no discrepancy in the [selected CPU replays](reports/reviews/cpu-replay.md) that would call for retraining. The [earlier review and reproduction commands](reports/reviews/independent-review.md), [statistical checks](reports/reviews/independent-neuron-claims.md) and [replay table](reports/reviews/independent-controller-table.md) remain available.

<!-- pointmass-precision -->
**What could the PointMass reader see?** At the precision shown to the reader, 9 of 32 pairs had equal numeric inputs. In 3 of those pairs, even the printed field values were identical. Those identical inputs carried 1,266 unequal response labels across the native and rotated targets. The other numeric ties differed only in the signs of rounded zeros. The registered score includes all pairs. [Check the printed inputs and sensitivity analysis](reports/reviews/reader-evidence.md).
<!-- end-pointmass-precision -->

**Can a shorter calculation keep the same behavior?** We replaced the smallest MountainCar controller with three rules. Both unedited controllers reached the flag on every reserved start. Silencing the corresponding signal delayed the climb much more in the smaller model, which sometimes timed out. The [paired analysis](reports/reviews/independent-causal-claims.md) counts decisions up to arrival or the time limit. [Watch the four cars](#mountaincar--same-direction-different-delay) or [inspect the rules and controls](reports/experiments/ars-circuit/experiment.md).

The same foot can rise on one walk and fall on another. [Watch the same body try both targets](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html). Holding one neuron high raised the marked foot on average when the goal was east. With the goal to the south the whole body crouched, bringing all four feet closer to the floor. [See the paired test and its limits](reports/experiments/foot-goal/experiment.md).

**[Watch Ant change its gait](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4).** Holding different neurons made Ant veer left, crouch or change the angle of a hip. A stronger intervention, twice the largest activation in the discovery sample, raised a foot or tilted its torso. The films use this sampled maximum as the reference. Some [full recordings contain higher peaks](reports/reviews/independent-film-levels.md). The foot rose while the rest of the body stayed close to the ground. Separate attempts to increase whole-body clearance or make Ant tip over [failed their tests](reports/experiments/ant-posture/experiment.md).

The target direction mattered. With targets all around Ant, the lower stance and hip change remained clear on average. The tilt weakened, and the leftward shift and foot lift became uncertain. Some edits moved several body parts at once. These [experiments](reports/ant-posture-protocol.md) show what we can change in this one trained controller. They leave open how it uses those neurons during ordinary walking.

**Holding a neuron's output for longer changed the way Ant moved.** With the goal unchanged, different edits shifted its path to the right, turned its torso counterclockwise and slowed its forward travel. [Each selected effect replicated](reports/experiments/ant-hold/experiment.md) on new starts against matched neurons and random changes of the same size. Turning and slowing often happened together. These tests used targets near a single direction. See the [design](reports/ant-clamp-protocol.md) and [independent checks](reports/reviews/18-ant-holds.md).

<!-- posture-films -->
<a id="more-ant-neurons-in-motion"></a>
<a id="watch-a-single-neuron-change-the-walk"></a>

## Steering videos by strength of evidence

**[Play all 8 replicated Ant edits in order · 82.3 seconds](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4?v=7f1ace3a)** · [Chapters and frame checks](results/ant-posture/highlights.json)

**8 of 10 Ant edits passed** their planned tests against the original controller, matched neurons and random directions on 128 fresh starts per study. We put the most consistent results first, using 64 additional starts with goals around the full circle to check how far the effects transfer. This [post hoc ordering](docs/video-evidence.md) leaves the original tests unchanged.

### How to watch the Ant clips

Read each row of robots from left to right. All three start with the **same body pose and goal**. **Teal** uses the trained controller unchanged. **Purple** spreads a change of the same size across the same layer in a random direction. It shows one draw from the controls. **Orange** holds the output of one neuron at the displayed value while the rest of the controller keeps responding to the body. L and U count hidden layers and neurons from zero. The ring around a hip or foot marks a body part we measure. We never move a joint by hand.

**First edited decision** compares commands while all three bodies still have identical inputs. We name the motor whose command changed most between orange and teal. Its command ranges from −1 to +1. The sign gives the direction of the motor drive. The joint may still be moving the other way. After that first command the bodies can diverge, so later changes include feedback. Select **Inspect this trial** to see each command and the neuron output before every overwrite. [How these values were measured](docs/video-evidence.md#what-changed-inside-the-controller)

**Before** the edit the three runs coincide. During **Hold** (0.20–2.20 s on the clock), watch for the orange movement to separate from both controls. At **Release** the unmodified controller takes over from each new pose. An **Arrived** panel freezes at the first hit. **Window ended** means the robot ran out of observation time. Playback is at half speed.

**Read the lower panels together.** On a map, the square is the start and the gold circle is the goal. On a time plot, the shaded band marks the hold. The gold arrow on the robot follows its torso. The upper number at right compares orange with teal for this start. The mean below it averages that difference across the main test. A positive change points in the predicted direction, even for a drop in height or a loss of progress. Each clip shows a start closest to the median effect. Select an animation for the full MP4.

**Which start was filmed?** The middle two effects are equally close to the exact median. Rounding favored the later start for the rightward shift, torso tilt and hip rotation. We kept those clips. [Replay the earlier tied starts](docs/video-evidence.md#tied-examples) specified by the protocols. All starts contribute to the estimates.

[Inspect limb and posture trials](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#posture) · [Inspect path and turning trials](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#films) · [Compare all estimates](#ant-evidence-by-neuron)

**After release** compares two snapshots. Pause an individual MP4 at **4.40 s** and **4.90 s**. Its clock shows 2.20 and 2.45 seconds. Between them the original controller makes 5 decisions from each body’s new pose. Or select **Replay other starts** and switch between **Release** and **+0.25 s**. The numbers for those two instants are separate from the average or peak during the hold. [Compare all starts](#what-happens-when-the-edit-ends)

**[Replay any Ant start in 3D](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html)** · [How typical was the first command?](#how-typical-was-the-first-command) · [How typical was the ending?](#how-typical-was-the-ending) · [How the replays work](docs/replay.md)

Choose a movement and a start, or select a dot below the replay. The camera opens at release. Press **Play** to watch from the beginning. Try the side view for height and the overhead view for turning. The full-circle trials have two panels because they compared only the original and the held neuron.

### Strongest support across target directions

#### L1 U229 · Lower torso

**Passed.** The effect had the predicted sign on 100.0% of paired starts in the main test. The full-circle estimate was +0.192 [+0.171, +0.214]. The entire interval exceeds the original size requirement.

Watch the orange legs spread as the torso settles close to the floor. Its mean height during the hold is 0.375, compared with 0.588 for teal and 0.555 for purple. Purple also makes little progress, yet its torso stays higher on average. The low stance and the delay are different effects.

**First edited decision.** The neuron output changed from 0.00 to 26.18. The largest motor change was at hip 2. Its command was +0.98 in teal, -0.97 in purple and +0.21 in orange. This motor changed most on 57 of 128 starts.

**After release.** Orange rises from 0.371 to 0.468. Its torso is still 0.193 units below teal’s, down from a gap of 0.247.

**Time to goal** · teal 4.20 s · purple 5.60 s · orange 5.65 s

[![L1 U229 · Lower torso. Original, matched random change and held neuron on the same Ant start.](docs/ant-crouch.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-crouch.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-crouch.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-crouch#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-crouch) · [Qwen’s examples for L1 U229](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.485#rule-fields) · [Recorded start 024](results/ant-posture/replicate/024.npz)

#### L2 U104 · Hip 1 rotated toward negative angles

**Passed.** The effect had the predicted sign on 100.0% of paired starts in the main test. The full-circle estimate was +39.7° [+37.0°, +42.5°]. The entire interval exceeds the original size requirement.

Follow the ring at the base of the leg in the overhead view. The orange hip swings toward a negative angle and stays there for much of the hold. Its mean angle is -21.8° versus +23.5° for teal and -4.2° for purple. The positive 45.3° in the score counts how far the angle **decreases** relative to teal.

**First edited decision.** The neuron output changed from 0.00 to 26.28. The largest motor change was at hip 1. Its command was +0.37 in teal, -0.92 in purple and -0.84 in orange. This motor changed most on 56 of 128 starts.

**After release.** The angles reverse order. Orange swings from −30.1° to +11.2° as teal swings from +30.1° to −14.7°. The orange joint goes from 60.3° below teal to 25.8° above it.

**Time to goal** · teal 3.20 s · purple 3.40 s · orange 4.80 s

[![L2 U104 · Hip 1 rotated toward negative angles. Original, matched random change and held neuron on the same Ant start.](docs/ant-hip.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-hip.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-hip.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-hip#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-hip) · [Qwen’s examples for L2 U104](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.616#rule-fields) · [Recorded start 040](results/ant-posture/replicate/040.npz)

### Effects that persisted with a caveat

#### L1 U3 · Less forward progress

**Passed.** The effect had the predicted sign on 99.2% of paired starts in the main test. The full-circle mean stayed positive at +3.838. Only 76.6% stayed healthy and upright there.

Watch the orange dot on the map. Its legs move and its body turns, but the dot barely leaves the start. By release, teal has advanced 6.17 units along the goal direction, purple 1.54 and orange just 0.003. When the hold ends, orange starts crossing the gap and reaches the goal after teal.

**First edited decision.** The neuron output changed from 0.00 to 25.52. The largest motor change was at hip 3. Its command was -0.91 in teal, +0.50 in purple and +0.93 in orange. This motor changed most on 16 of 128 starts.

**After release.** Orange moves forward by 0.225 units, but teal covers 0.822. The gap initially grows from 6.17 to 6.76 units.

**Time to goal** · teal 3.30 s · purple 5.25 s · orange 5.05 s

[![L1 U3 · Less forward progress. Original, matched random change and held neuron on the same Ant start.](docs/ant-delay.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-delay.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-delay.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-delay#films) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-delay) · [Qwen’s examples for L1 U3](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.259#rule-fields) · [Recorded start 071](results/ant-hold/replicate/071.npz)

#### L2 U250 · Torso tilt

**Passed.** **Twice the sampled discovery maximum.** The effect had the predicted sign on 98.4% of paired starts in the main test. The full-circle mean stayed positive at +5.9°. Its lower bound fell short of the original size requirement.

Follow the gold arrow fixed to the torso. It tilts upward on the orange body and the orange line settles above the other two. The body’s X axis averages 17.2° above horizontal, versus 2.9° for teal and -2.0° for purple. This measures the tilt of the body while its legs can still touch the floor.

**First edited decision.** The neuron output changed from 0.00 to 24.20. The largest motor change was at hip 2. Its command was +0.98 in teal, +1.00 in purple and -0.69 in orange. This motor changed most on 79 of 128 starts.

**After release.** The orange arrow drops from 18.3° to 8.8° above horizontal. Teal’s arrow is still pointing slightly down at −1.1°.

**Time to goal** · teal 2.90 s · purple 3.95 s · orange 4.65 s

[![L2 U250 · Torso tilt. Original, matched random change and held neuron on the same Ant start.](docs/ant-lean.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-lean.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-lean.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-lean#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-lean) · [Qwen’s examples for L2 U250](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.762#rule-fields) · [Recorded start 107](results/ant-posture/replicate/107.npz)

### Hopper · Does silencing one neuron change the pace?

**L1 U233 passed all three speed comparisons without a new fall.** The mean speed change from the original was +0.098 units per second (95% interval +0.096 to +0.100). Changes in mean speed relative to intact were L0 U77 +4.6% and L1 U233 +6.9%. The tests compare against control averages. Individual controls also improved speed. Suppressing any one of L0 U42, L1 U169, L1 U198 beat the selected neuron in the same layer on every start.

Read from the top down. Teal uses the original policy. Purple adds a change in a fixed random direction. Orange holds L1 U233 at zero from the first decision. Each row has the same starting body, scale and clock. Follow the white torso markers against the vertical lines. By 8.00 seconds, teal had travelled 11.30 units, purple 11.30 and orange 12.08. All three finished upright. This is start 047, closest to the median change for this neuron. The bottom numbers compare speed across all 64 starts. Purple shows just one of the random controls.

[![Hopper from the side in three synchronized lanes, original, random and held at zero.](docs/hopper-speed.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/hopper-speed.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/hopper-speed.mp4) · [All starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#hopper-film) · [Qwen’s examples for L1 U233](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.489#rule-fields) · [Filmed trial](results/hopper-hold/trips/047.npz) · [Both neurons and controls](reports/experiments/hopper-hold/experiment.md)

### PointMass · Controlled test at one fixed target

PointMass tries to stay at the center. We hold one neuron at a time and measure where the mass goes. Moving away can tell us how a motor command changes even when it costs reward.

The [independent screen check](results/point-hold/audit/screen.json) recovered the frozen candidates L1 U142 and L1 U18.

The joint test **passed** on 128 new starts. Mean shifts along the predicted directions were 0.1844 and 0.0999 distance units. The mean displacement vectors were 126.4° apart.

Most controls also moved the mass off target. The evidence concerns **which direction** it moved. Target membership was 100% before intervention. After release it recovered to 100% and 100% by the end of the observation window. We did not test a different target.

Both panels start with the mass already inside the gold target. The teal dot stays near the center. Follow the orange ring in each panel. Holding the neuron on the left sends it diagonally up and right. With the other neuron held, the ring curves down and finishes to the right of center at release. The purple control in that panel travels up and right instead. After release, both orange rings return to the same target. The numbers below the plots average many starts.

[![Two PointMass trials. Orange goes up and right in the left plot and curves down in the right plot. Both return to the gold target.](docs/point-directions.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4) · [Start 087](results/point-hold/replicate/087.npz) · [Explore individual starts and controls](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#point-movie) · [Qwen’s examples for L1 U142](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=pointmass.442#rule-fields) · [Qwen’s examples for L1 U18](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=pointmass.318#rule-fields)

[Design](reports/point-hold-protocol.md) · [Results and controls](reports/experiments/point-hold/experiment.md) · [Review](reports/reviews/22-point-holds.md)

### Uncertain beyond the tested sector

#### L2 U41 · Leftward shift

**Passed.** The effect had the predicted sign on 96.9% of paired starts in the main test. The average across the full circle was uncertain.

Use the graph below the robots. Up on this graph means left of the original direction to the goal. The orange trace first dips with the others, then crosses above zero. At release orange is 0.63 units to the left of its starting line while teal is 0.76 to the right. The gap between them is 1.39 units. Orange turns back toward the same goal.

**First edited decision.** The neuron output changed from 0.00 to 34.77. The largest motor change was at hip 3. Its command was -0.47 in teal, +0.86 in purple and +0.53 in orange. This motor changed most on 55 of 128 starts.

**After release.** The sideways gap in this clip narrows from 1.39 to 1.00 units. Across the matched starts it widens on average.

**Time to goal** · teal 3.65 s · purple no arrival by 6.20 s · orange 4.65 s

[![L2 U41 · Leftward shift. Original, matched random change and held neuron on the same Ant start.](docs/ant-left.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-left.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-left.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-left#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-left) · [Qwen’s examples for L2 U41](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.553#rule-fields) · [Recorded start 017](results/ant-posture/replicate/017.npz)

#### L3 U34 · Counterclockwise turn

**Passed.** The effect had the predicted sign on 94.5% of paired starts in the main test. The average across the full circle was uncertain.

Watch the gold arrows, then compare the paths below. From the start of the hold, teal turns 40.56° clockwise and purple turns 37.83° clockwise. Orange turns 13.79° counterclockwise. The displayed 54.3° is the **difference** between orange and teal. Orange travels less far toward the goal while turning.

**First edited decision.** The neuron output changed from 3.31 to 20.38. The largest motor change was at hip 2. Its command was -0.59 in teal, +0.53 in purple and -1.00 in orange. This motor changed most on 104 of 128 starts.

**After release.** The orange arrow swings back past its initial heading to 6.1° clockwise. Teal is 28.5° clockwise, so the two headings are still 22.4° apart.

**Time to goal** · teal 2.95 s · purple 4.05 s · orange 4.45 s

[![L3 U34 · Counterclockwise turn. Original, matched random change and held neuron on the same Ant start.](docs/ant-rotation.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-rotation.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-rotation.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-rotation#films) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-rotation) · [Qwen’s examples for L3 U34](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.802#rule-fields) · [Recorded start 014](results/ant-hold/replicate/014.npz)

#### L0 U217 · Rightward shift

**Passed.** The effect had the predicted sign on 93.0% of paired starts in the main test. The average across the full circle was uncertain.

Imagine facing the gold circle to the right of the map. Your right is now **down** on the screen. Orange drifts 0.75 units to that side while teal ends the hold 0.23 units to the left. Purple also drifts right, by less. Watch orange curve back toward the circle after release.

**First edited decision.** The neuron output changed from 2.54 to 5.53. The largest motor change was at hip 4. Its command was +0.50 in teal, +0.57 in purple and +0.89 in orange. This motor changed most on 39 of 128 starts.

**After release.** The return is gradual. Orange stays to the right of teal and the gap first grows from 0.99 to 1.02 units.

**Time to goal** · teal 3.45 s · purple 3.35 s · orange 3.55 s

[![L0 U217 · Rightward shift. Original, matched random change and held neuron on the same Ant start.](docs/ant-sideways.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-sideways.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-sideways.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-sideways#films) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-sideways) · [Qwen’s examples for L0 U217](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.217#rule-fields) · [Recorded start 035](results/ant-hold/replicate/035.npz)

#### L1 U165 · Foot 1 lift

**Passed.** **Twice the sampled discovery maximum.** The effect had the predicted sign on 92.2% of paired starts in the main test. The average across the full circle was uncertain.

The ring tracks the tip of the same leg even when the torso hides it. That foot rises and falls in each panel. Across the hold the marked foot averages 0.463 units above the floor for orange, 0.298 for teal and 0.275 for purple. Other legs remain available for support. Orange turns and misses the target within this clip.

**First edited decision.** The neuron output changed from 6.48 to 24.62. The largest motor change was at ankle 4. Its command was +0.14 in teal, -0.82 in purple and -0.79 in orange. This motor changed most on 4 of 128 starts.

**After release.** Orange and purple look similar at release. The orange tip rises from 0.629 to 0.699, while purple’s drops from 0.603 to 0.223. The teal tip is at 0.315 at the second instant.

**Time to goal** · teal 2.65 s · purple 4.45 s · orange no arrival by 6.20 s

[![L1 U165 · Foot 1 lift. Original, matched random change and held neuron on the same Ant start.](docs/ant-foot.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-foot.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-foot.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-foot#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot) · [Qwen’s examples for L1 U165](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.421#rule-fields) · [Recorded start 061](results/ant-posture/replicate/061.npz)

**What if the goal moves?** With targets around the full circle, the same edit raised the marked foot on 29 starts and lowered it on 35. Compare the middle of the distribution with both extremes. The numbers are changes in mean foot height. These starts also differ in body pose.

[Lowest (-0.360)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot&set=bearings&start=55) · [Nearest the median (-0.037)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot&set=bearings&start=8) · [Highest (+0.590)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot&set=bearings&start=1)

**Does changing only the target matter?** We restored the same starting state and switched the goal. The same hold raised the marked foot by 0.132 units for an eastern goal and lowered it by 0.127 for a southern one. The difference was 0.259 (95% interval 0.215 to 0.304). After averaging the two warm-ups, 56 of 64 bodies showed both signs. To the south, all four feet were lower on average and the torso dropped by 0.151. Relative to the torso the marked foot actually rose by 0.024 on average. The effect involves the whole gait.

[**Play the four walks together**](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html) · [All controls](reports/experiments/foot-goal/experiment.md) · [Test specified before the new walks](reports/foot-goal-protocol.md)

[![Four synchronized Ant walks. Compare original and held within each target row.](docs/goal-switch-screen.png)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2)

The two rows use different targets. Compare orange with teal **within each row**. The gold ring identifies foot 1. The tiny charts trace its height above the ground. The numbers beside the robots change as you play. The means use the whole hold. In the screenshot, body 017 shows a small mean rise (+0.016) in the top row even though the orange foot is lower at this instant. The bottom row shows a mean change of -0.150.

With the first four actions toward the east, the average changes across bodies were +0.120 east and -0.147 south. [Switch the warm-up to south](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html?warm=south) to see the other starting gait (+0.143 east, -0.107 south). Use **Sample maximum** to try a weaker hold.

**[Watch the 24-second comparison](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2)** at half speed. Each chapter starts at the switch. East and south in the last two columns refer to the current target. A positive number means the held foot was higher on average than the original. The maximum is the highest activation in the discovery sample.

| Jump to | Warm-up | Neuron held at | East | South |
| --- | --- | --- | ---: | ---: |
| [0:00](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=0) | East | Twice sample maximum | +0.016 | -0.150 |
| [0:06](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=6) | South | Twice sample maximum | +0.199 | -0.109 |
| [0:12](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=12) | East | Sample maximum | -0.212 | -0.092 |
| [0:18](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4?v=69059fa2#t=18) | South | Sample maximum | +0.087 | -0.050 |

The third chapter shows a counterexample. At the sampled maximum after an eastward warm-up, the foot drops for **both** targets. These rows describe a single body. The group estimates above use all the new bodies.

**What made this neuron fire?** [Inspect Qwen’s examples](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.421#rule-fields). In rows 4 and 5, the goal lies toward positive x (`goal_dx` above zero) and the torso is moving down (`vz` below zero). Yet the responses are +3.97 and -1.78 standard deviations from the mean. Those signs alone cannot predict the response. The rows are separate observations from discovery. The film asks a different question about what happens when we force the response high.

### MountainCar · Same direction, different delay

The original network and a smaller model made from three rules both push the car back and forth to build momentum. **Read across each row.** The left car uses its usual commands. On the right we set the response of neuron 8 in the top row, or its fitted velocity rule in the bottom row, to zero for the rest of the trip. The purple car here is the unchanged three-rule model.

**Watch the push bar and the slope.** All four cars start just left of the valley floor, rolling downhill to the right at +0.0189. They pass the bottom on decision 4. At the first decision the edit changes the original push from +0.359 to +0.428 and the smaller model’s push from +0.399 to +0.573. A stronger push to the right on this pass does not guarantee an earlier finish.

[![Four cars on the same hill. At decision 116, only the car with the velocity rule silenced is still moving.](docs/ars-suppression.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ars-suppression.mp4)

**Follow the two bottom cars.** Position increases to the right. On its first swing the lower-right car gets farthest to the right. It turns back at position -0.092, compared with -0.165 for purple. On the return it only gets back to -0.747, while purple reaches -1.175. The lower-right car reverses direction 8 times before finishing. Each other car reverses 2 times. These counts describe the filmed visit. Use **Jump to a turnaround** in the replay to compare them.

**Pause at 4.64 seconds** (decision 116). The original cars reached the flag in 105 and 116 decisions. The lower-left car took 108. The lower-right car is rolling left at -0.0070 even as its next push points right (+0.646). It has to swing back again. It reaches the flag at decision 402. The extra delay is 11 decisions in the network and 294 in the smaller model. The numbers at the bottom compare the two cars in each row. A car that arrives freezes.

Across 255 matched starts, the average delay, capped at the original time limit, was **35.0 versus 284.7 decisions**. The preselected test required the direction to match. The difference in size was +249.629 (+228.842 to +270.722) decisions, with a paired 95% interval. This film shows the visit nearest the median difference. The smaller model’s delay was larger on 396 visits, smaller on 40 and equal on 74. It ran out of time on 8 silenced visits. In the viewer, **Time limit** shows one of those misses.

[Full MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ars-suppression.mp4) · [Replay this visit and counterexamples](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ars-replay.html?start=170&visit=2) · [Exact rules and controls](reports/experiments/ars-circuit/experiment.md) · [How we chose the visit](docs/ars-circuit.md#how-the-illustration-will-be-chosen)

### Exploratory evidence from MountainCar

The delay was seen before adding the matched controls. This comparison carries less weight than a fresh, planned replication.

#### A car that needs longer to climb the hill

Holding MountainCar ARS neuron **8** at zero changed how the car built momentum. From the same saved state the original took **84** decisions to reach the flag, the first random direction took **82**, and the edited car took **96**. The 12-decision delay is closest to the median across individual visits.

Watch the cars roll left before they climb toward the flag on the right. The push bar shows the motor command. The velocity tells you which way the car is actually moving. The graph below tracks position along the road, so its lowest point is the farthest left the car goes. Orange reverses direction later. Teal and purple are already near the flag when orange is still low on the hill. Each car freezes at its first arrival.

[![Three cars start together. With unit 8 suppressed the orange car reaches the flag later.](docs/car-ars.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4)

Across 127 matched starts, the average delay was **41.3 decisions** (paired 95% interval 34.4 to 48.2). After averaging both visits, 84.3% of starts showed a delay. Suppression took 29.0 decisions longer than zeroing other units and 32.1 longer than changes of the same size in random directions. All arms reached the flag. These additional controls were designed after seeing the original delay.

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4) · [Explore every matched start](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#car-movie) · [Qwen’s examples for the held neuron](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=car-ars.8#rule-fields) · [Control comparisons](reports/experiments/car-hold/experiment.md) · [Reproduce the film](docs/transfer.md#sustained-mountaincar-comparison)

### Movements that failed their tests

#### L2 U182 · Peak clearance

**Did not pass.** The interval includes zero. We did not establish the proposed increase.

Watch the peaks inside the shaded band. The trace tracks the **lowest** part of the entire robot at each instant. The highest such gap is 0.179 for orange, 0.187 for teal and 0.247 for purple. Orange reaches the goal first in this clip, but that tells us about travel time. The test asked whether the whole body cleared the floor by more.

**First edited decision.** The neuron output changed from 0.00 to 8.33. The largest motor change was at hip 1. Its command was +0.71 in teal, +0.01 in purple and +0.81 in orange. This motor changed most on 62 of 128 starts.

**After release.** The lowest orange surface moves from −0.023 to 0.173. A negative value means slight overlap with the simulated floor. Purple is higher at the later instant (0.250).

**Time to goal** · teal no arrival by 6.20 s · purple 4.00 s · orange 3.10 s

[![L2 U182 · Peak clearance. Original, matched random change and held neuron on the same Ant start.](docs/ant-spring.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-spring.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-spring.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-spring#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-spring) · [Qwen’s examples for L2 U182](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.694#rule-fields) · [Recorded start 015](results/ant-posture/replicate/015.npz)

#### L0 U21 · Time inverted

**Did not pass.** The estimated change was in the opposite direction.

The bodies rock as the legs move. A line would jump from zero to one if the torso tipped far enough that its up axis pointed below horizontal. All three traces overlap at zero here. No robot flips in this example. The negative mean below the example reflects other starts where the original spent more time inverted.

**First edited decision.** The neuron output changed from 0.00 to 2.60. The largest motor change was at hip 4. Its command was +0.25 in teal, +0.08 in purple and +0.42 in orange. This motor changed most on 72 of 128 starts.

**After release.** All three bodies remain right side up at both snapshots. The tilted legs do not indicate a flip.

**Time to goal** · teal 3.25 s · purple 3.10 s · orange 3.50 s

[![L0 U21 · Time inverted. Original, matched random change and held neuron on the same Ant start.](docs/ant-inversion.gif)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-inversion.mp4)

[MP4](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-inversion.mp4) · [Inspect this trial](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?clip=ant-inversion#posture) · [Replay other starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-inversion) · [Qwen’s examples for L0 U21](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.21#rule-fields) · [Recorded start 000](results/ant-posture/replicate/000.npz)

### Ant evidence by neuron

Paired means and descriptive 95% intervals follow the video order. Positive values indicate the proposed change. Angles use degrees, inverted time uses percentage points (pp), and other measures use simulator distance units. Arrivals cover the main test through recovery. Different movements often changed together.

| Movement | Neuron | Hold level | Narrow sector | Full circle | Arrived with edit / original |
| --- | --- | ---: | ---: | ---: | ---: |
| Lower torso | L1 U229 | 26.176 | +0.224 [+0.215, +0.233] | +0.192 [+0.171, +0.214] | 93.8% / 94.5% |
| Hip 1 rotated toward negative angles | L2 U104 | 26.284 | +43.9° [+42.6°, +45.1°] | +39.7° [+37.0°, +42.5°] | 93.8% / 94.5% |
| Less forward progress | L1 U3 | 25.517 | +5.984 [+5.776, +6.171] | +3.838 [+3.376, +4.312] | 76.6% / 93.8% |
| Torso tilt | L2 U250 | 24.203 above | +15.1° [+13.9°, +16.4°] | +5.9° [+3.3°, +8.3°] | 93.8% / 94.5% |
| Leftward shift | L2 U41 | 34.775 | +1.431 [+1.296, +1.569] | +0.025 [−0.306, +0.360] | 96.1% / 94.5% |
| Counterclockwise turn | L3 U34 | 20.375 | +55.5° [+45.7°, +68.3°] | +4.4° [−11.9°, +23.0°] | 89.1% / 93.8% |
| Rightward shift | L0 U217 | 5.530 | +0.958 [+0.820, +1.091] | −0.021 [−0.279, +0.226] | 95.3% / 93.8% |
| Foot 1 lift | L1 U165 | 24.617 above | +0.164 [+0.141, +0.187] | −0.004 [−0.048, +0.042] | 79.7% / 94.5% |
| Peak clearance | L2 U182 | 8.329 | −0.004 [−0.029, +0.021] | −0.034 [−0.078, +0.010] | 96.9% / 94.5% |
| Time inverted | L0 U21 | 2.601 | −1.7 pp [−3.5 pp, −0.3 pp] | −1.0 pp [−3.0 pp, +0.0 pp] | 97.7% / 94.5% |

**Path and turning** · [Design](reports/ant-clamp-protocol.md) · [Controls and uncertainty](reports/experiments/ant-hold/experiment.md) · [Audit](reports/reviews/18-ant-holds.md) · [Reproduce the videos](docs/ant-holds.md#replay-the-films)

**Posture and limbs** · [Design](reports/ant-posture-protocol.md) · [Cross-effects and controls](reports/experiments/ant-posture/experiment.md) · [Audit](reports/reviews/23-ant-posture.md) · [Reproduce the videos](docs/ant-posture.md)

### How typical was the first command?

We chose each film for a movement close to the median. The motor commands can still be unusual. In the foot-lift film, ankle 4 changed most on the first edited decision. That happened on 4 of 128 starts. The most frequent motor was hip 2 on 67 starts. The ring shows the foot being measured. A different leg can change how the body is supported.

![Most changed motor at the first edited decision across starts. Outlines mark the motor in each film.](docs/film-commands.svg)

Each number counts starts on which that motor had the largest absolute command change between the held and original controllers. Each start counts once per row. Orange outlines mark the motor in the filmed trial. Darker cells mean more starts. The counts do not measure the size of the change. [Calculation and checks](docs/video-evidence.md#what-changed-inside-the-controller)

### What happens when the edit ends?

Each entry compares orange with teal on the same starts. Release and Later give mean orange minus teal, at release and a quarter-second later in the main test. A negative gap means lower, less forward, farther right or more clockwise for the corresponding measurement. Height and travel use simulator units. Inversion uses percentage points (pp). Change is the later gap minus the gap at release.

[![Each dot is a paired start. Gold marks the hip reversal and leftward path shown in the films.](docs/film-release.svg)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/film-release.svg)

The green area on the left marks starts where the orange hip angle went from smaller than teal’s to larger. On the right it marks an increase in orange’s leftward position relative to teal. The filmed hip is inside the shaded region. The filmed leftward shift is outside it. We chose these two contrasts after inspecting the recordings. [Open the chart and select a dot to replay its start.](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/film-release.svg)

| Neuron and measure | Pairs | Release | Later | Change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1 U229 · Torso height | 127/128 | −0.213 | −0.087 | +0.126 | +0.102 to +0.149 |
| L2 U104 · Hip 1 angle | 127/128 | −47.0° | +6.4° | +53.5° | +49.4° to +57.6° |
| L1 U3 · Forward travel | 128/128 | −5.984 | −6.559 | −0.575 | −0.622 to −0.526 |
| L2 U250 · Torso tilt | 127/128 | +16.0° | +12.1° | −3.9° | −6.9° to −0.9° |
| L2 U41 · Leftward travel | 127/128 | +1.434 | +1.564 | +0.131 | +0.095 to +0.166 |
| L3 U34 · Turn since hold began | 128/128 | +55.5° | +39.2° | −16.3° | −18.9° to −13.7° |
| L0 U217 · Leftward travel | 128/128 | −0.958 | −1.030 | −0.072 | −0.110 to −0.035 |
| L1 U165 · Foot 1 height | 127/128 | +0.133 | +0.206 | +0.072 | +0.002 to +0.142 |
| L2 U182 · Lowest surface | 127/128 | +0.016 | +0.004 | −0.012 | −0.043 to +0.020 |
| L0 U21 · Inverted | 127/128 | −3.15 pp | −3.15 pp | 0 | No variation |

The average hip angle difference changes sign, while the forward distance gap grows. Once the hold ends, the same controller sees different poses, speeds and distances to the goal. These two frames cannot tell us how long a difference lasts or what caused it to persist.

Only pairs recorded at both times enter either column. A frozen arrival frame supplies no later observation. The intervals use 10,000 paired bootstrap resamples and describe each change separately. The comparison was chosen after viewing the films. It leaves the original tests and ranking unchanged.

[How the snapshots were measured](docs/video-evidence.md#what-happens-after-release)

### How typical was the ending?

The foot-lift clip ends with orange still short of the goal. Across all 128 starts, 102 reached it with that edit. Half had arrived by 5.50 s, compared with 3.40 s without the edit. We chose the clip for a typical change in foot height. Its ending was less common.

![Cumulative goal arrivals for every Ant film in evidence order, with time to 50% arrival](docs/film-arrivals.svg)

Each curve shows the fraction of runs that reached the target by that point on the simulation clock. Purple averages all 8 random directions per start. Each video shows just one. The times at right mark the first moment at which at least half had arrived. The two studies used different sets of starts near the same goal direction. These descriptive comparisons do not affect the movement tests. [Calculation and checks](docs/video-evidence.md#time-to-goal)
<!-- end-posture-films -->

**Short rules worked better on the original neurons.** On trips the rules had never seen, a small decision tree predicted a neuron's response better on average than it predicted a random mixture of responses from the same layer. The [primary result](reports/summary.md#h1--individual-neurons-versus-rotations) cleared the threshold we set before running the study. The advantage was largest near the inputs. In the final layer, even the original neurons were difficult to predict. The [independent review](reports/reviews/11-neuron-prediction.md) explains how one missed trip affected that score.

![Prediction skill of original neurons minus random rotations, with paired bootstrap intervals](docs/rule-effects.svg)

[Inspect the random rotations](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#fit-summary) to see how individual draws differ. Prediction tells us what a neuron responds to. The steering trials test how changing that response affects movement.

**No Ant candidate passed the original five-decision steering test.** Several rules predicted which target would make a neuron more active. Copying that activity changed the motor commands. The ant's path did not reliably shift toward the other target more than it did under the matched controls. [Compare the swaps](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#causal) with random changes of the same size, from the same pose.

The [sustained intervention study](reports/ant-clamp-protocol.md) asks what happens when we hold one response across several strides and then release it. It tested sideways motion, torso rotation and reduced progress on new starts. Each film compares the same starting body, target and simulation clock across the original and manipulated runs. [Reproduction guide](docs/ant-holds.md).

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

**Ant follows the requested destination.** In the [held-out comparison](reports/summary.md#locked-goal-reaching-check) the original controller reached almost every target. Giving it another goal from the same set sharply reduced arrivals at the scored target. Sending zero commands earned a higher cumulative reward. Misses ran longer and the [per-step bonus](reports/reviews/independent-controller-replays.md) accrued even on unhealthy steps. The [trial review](reports/reviews/09-goal-use.md) explains why first arrival matters.

![Fraction reaching the scored goal by each decision on matched held-out starts](docs/first-hits.svg)

[Scrub through the arrivals](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#pilot) to see how quickly successes accumulate. Each panel keeps all starts in the denominator, even after a timeout.

**Explore the explanations.** The [neuron browser](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#inventory) pairs each native Ant unit’s mathematical rule with its local Qwen 3.5 description. The [frozen inventory](results/ant-sb3/language/frozen.json) also includes the comparison panel, and the [audit](results/ant-sb3/audit/writer-complete.json) verifies the discovery prompts. A readable description can still predict the wrong response. The separate Gemma 4 test measures that risk.

**Check what Qwen actually saw.** Compare [Ant’s foot example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=ant-sb3.421#rule-fields) with [a hill climber sensitive to velocity](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=car-ars.8#rule-fields) and [a PointMass example with no variation](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=pointmass.3#rule-fields). Change the input above the table. The green bars show responses the model saw. The purple bars show what a short decision tree predicts for the same observations. These [discovery examples](docs/writer-evidence.md) help explain a rule. The separate scores use new trips.

**The first language check failed.** In [calibration](results/ant-sb3/audit/calibration.json), Gemma 4 performed near chance when given even a correct rule. Reversing the rule rarely changed its choices. With no description, it always returned the same alternating sequence. The [registered language result](reports/preregistration.md#h2--do-words-predict-activity) must therefore remain inconclusive. This leaves the accuracy of Qwen’s descriptions unresolved. The numerical and intervention tests use their own evidence.

Asking [one question per prompt](reports/experiments/ant/reader-diagnostic.md) made the reader more responsive to the rule. Its [overall accuracy](results/ant-single/audit/calibration.json) still fell short. The [paired breakdown](reports/progress.md) shows where this change helped and where it hurt.

**Gemma usually gave the same answers without the description.** On the unseen pairs, Gemma almost always alternated A and B. The [observed gain over shuffling](reports/summary.md#h2--blind-description-test) was very small and its interval included zero. Even with the most favorable possible answer key, the observed choices could have produced only a small gain. The [reader review](reports/reviews/15-ant-language.md) explains why this leaves Qwen’s descriptions unresolved.

![Fraction choosing A versus the observed response order on each common pair](docs/reader-patterns.svg)

[Inspect the actual questions](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#reader) for any Ant neuron or rotation control. Each teal bar shows how often Gemma picked A across targets. The orange marks show how often A actually had the larger response, counting ties as half. Different columns have different observations. The repeated choices alone cannot explain why the reader responded that way.

![The first Ant neuron in the explorer with Qwen’s rule, all common answers and a tied pair](docs/reader.png)

[Download GoalReachAnt from Hugging Face](https://huggingface.co/BurnyCoder/GoalReachAnt) for the original Stable-Baselines3 archive, a deterministic SafeTensors export and a runnable example. [Source and verification](docs/reference.md#model-mirror) explain how these relate to the training wrapper.

**We checked the controller against Farama.** The original NumPy implementation slightly changed some commands. We corrected it and retired those traces from the main study. The corrected actor reproduced every tested motor value and hidden response in Stable-Baselines3. Its motion and rewards matched Farama through arrival or timeout. See the [measured comparison](reports/summary.md), [rerun instructions](docs/reference.md), [original data](results/ant/) and [amendment](reports/amendment-01.md).

### What the unmodified Ant looks like

These are separate pilot trips with **no neuron edits**. The camera follows Ant on the left. On the right, the white square marks where it started, the teal line traces its path, and the dot marks its current position. The gold sphere on the floor and the circle on the map mark the same goal. Here the map keeps the world's positive Y direction up. The goal can be anywhere on the map.

**A successful trip.** Follow the teal dot as Ant curves toward the upper left. It still looks just outside the gold circle in the last frame. The camera shows poses immediately before each command, so the final action carries Ant the rest of the way. Compare “Distance now” beside the map with “Final distance” in the bottom strip.

![Unedited Ant approaches the gold target. The top view shows the route, and the footer records arrival after the last visible pose.](docs/ant.gif)

The [first recorded trip](results/ant-sb3/pilot/trips/0000-actor.json) plays at half speed. Arrival requires entering the circle. Ant can stop short of its exact center.

**A timeout.** The target is now toward the lower right. The path bends left and remains far from the circle. Compare how little the remaining distance changes with how far the simulation clock advances. This longer trip is sped up, so compare the map and clock across the two clips.

![Unedited Ant veers left of a distant target and runs out of time. Sampled poses play at five times normal speed.](docs/miss.gif)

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

The [corrected pilot](reports/summary.md) is complete. Ant usually found the real destination and rarely found it after the goal was shuffled. The [paired replay](results/ant-sb3/steering/pilot/summary.json) recovered the expected next action after swapping the entire hidden layer. In the [single-decision test](reports/summary.md#h3--paired-intervention-test), none of the selected neurons reliably redirected the next few steps toward the other goal. The [steering films](#steering-videos-by-strength-of-evidence) show a different intervention that keeps changing the same response across many decisions. [Raw pilot trips](results/ant-sb3/pilot/trips/) include the missed target and the start already inside the goal.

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

The [run matrix](reports/runs.md) links the weights and gives the layers, interventions, budgets and recovery checks. The [first circuit study](reports/experiments/ars-circuit/experiment.md) uses the smallest MountainCar controller. Results from one trained controller cannot measure variation across training seeds.

<!-- run-record -->
| Controller | Stage | Neurons | Qwen | Gemma | Tree gap | Language |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [GoalReachAnt](reports/experiments/ant/experiment.md) | Neuron study complete | 1,024 | 2,048 | 2,048 | +0.0599 | inconclusive |
| [MountainCar ARS](reports/experiments/car-ars/experiment.md) | Neuron study complete | 16 | 32 | 32 | +0.0628 | inconclusive |
| [MountainCar PPO](reports/experiments/car-ppo/experiment.md) | Neuron study complete | 128 | 256 | 256 | -0.0079 | inconclusive |
| [PointMass](reports/experiments/pointmass/experiment.md) | Neuron study complete | 500 | 1,000 | 1,000 | +0.0038 | inconclusive |
| [Swimmer](reports/experiments/swimmer/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0129 | inconclusive |
| [Hopper](reports/experiments/hopper/experiment.md) | Neuron study complete | 512 | 1,024 | 1,024 | +0.0792 | inconclusive |
| [BipedalWalker](reports/experiments/walker/experiment.md) | Neuron study complete | 128 | 256 | 256 | +0.0567 | inconclusive |

Qwen counts saved descriptions and Gemma counts completed question panels, including the rotated controls and failed attempts. The tree gap is test prediction skill for neurons minus skill for rotations. A dash means no estimate. An inconclusive language result can follow from reader calibration alone. Completing a test does not imply support for its hypothesis.

![Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.](docs/policies.svg)

Depth-three tree prediction skill for neurons minus random rotations. Each row uses a single pretrained controller. Car refers to MountainCar. Bars give pointwise 95% intervals over test starts and rotations. Positive values favor the original neurons. Different policies and tasks do not isolate the effect of a training algorithm.

How predictable was the activity? Tree and Linear predict ordinary neuron outputs on held-out trips. Mixed gives the same tree method random mixtures of each layer. Zero skill matches guessing the discovery mean. A score of one means zero squared error. The last three columns test Gemma separately on validation pairs with an exact rule, its reversal or no description.

| Controller | Tree | Mixed | Linear | Exact | Reversed | Absent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ant | 0.1759 | 0.1160 | 0.2496 | 49.2% | 50.8% | 53.1% |
| Car · ARS | 0.8378 | 0.7750 | 0.6349 | 51.6% | 46.1% | 50.8% |
| Car · PPO | 0.8435 | 0.8514 | 0.8896 | 52.3% | 47.7% | 53.9% |
| PointMass | 0.7218 | 0.7180 | 0.6400 | 60.9% | 49.2% | 51.6% |
| Swimmer | 0.9485 | 0.9356 | 0.9539 | 63.3% | 57.0% | 62.5% |
| Hopper | 0.8747 | 0.7955 | 0.8268 | 49.2% | 44.5% | 50.8% |
| BipedalWalker | 0.6929 | 0.6362 | 0.8057 | 52.3% | 50.8% | 53.1% |

The paired interval favored individual neurons for 5 of 7 controllers (Ant, Car · ARS, Swimmer, Hopper, BipedalWalker), favored mixtures for Car · PPO and included zero for PointMass. The lower endpoint exceeded the proposed 0.02 margin for Ant, Car · ARS, Hopper, BipedalWalker. These are separate comparisons on fixed checkpoints. They share tasks and cannot estimate prevalence across trained policies.

Ant illustrates why the two questions differ. Its native tree score of 0.1759 exceeds the mixed score of 0.1160, yet the native linear rule scores 0.2496. This last comparison is descriptive. Gemma failed the calibration requirements for 7 of 7 controllers. A failed reader leaves the quality of the explanations unresolved.

### Can three rules drive the car?

On fresh starts the frozen replacement fit-03 passed the planned test. It uses rules for units 4, 8 and 11. It stores 26 numerical values compared with 65 in the original network. It reached the flag on 256 of 256 starts, compared with 256 for the original. The average difference in commands was 2.91% of the full motor range. Silencing unit 8 added an average of 284.7 decisions until arrival or the time limit in the replacement and 35.0 in the original. Under suppression, the replacement timed out on 8 of 510 visits and the original on 0 of 510. The test required the same direction of change. The magnitude differed substantially. [All versions, controls and interventions](reports/experiments/ars-circuit/experiment.md)

![Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.](docs/ars-circuit.svg)

Validation only. Teal replaces the least influential hidden functions first, keeping the original readout. Purple reconstructs with the most influential rules first and refits the readout. The horizontal axis counts substituted units for teal and retained rules for purple. Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. The last four panels use one-sided confidence limits, not averages.

**Did we miss any activity?** 99 Ant neurons stayed constant in the discovery sample. 10 changed between sampled frames on those same trips. On new test trips we saw 7 change in the sample and 12 in the full recordings. Across discovery, validation and test, 16 distinct neurons changed from their sampled value. [All checked policies and recording counts](reports/experiments/activity-sampling/experiment.md)

**A burst that the sampling missed.** Hopper neuron L1 U172 had a positive response on every one of 640 recorded discovery, validation and test trips. Across all trips, positive responses occurred only within the range of decision indices 6 to 12. The sample went straight from index 0 to 32, so every recorded example sent to Qwen showed zero. [See the prompt](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields).

![Hopper activity by decision. Orange lines mark the observations kept for the rules.](docs/hopper-activity.svg)

**Which observations did Qwen pick?** On Swimmer, prediction accuracy was 65.58% with the observations named for each neuron and 66.02% with shuffled lists. The difference was −0.44 percentage points (95% interval −0.89 to +0.01). The point estimate goes against the prediction. The interval includes zero. Here a simple predictor learns the sign from recorded trips. This leaves the original language result unchanged. [Estimates and limitations](reports/experiments/rule-fields/experiment.md) · [Inspect each rule and its fields](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#rule-fields)
<!-- end-run-record -->

## Prior work and replication

The [complete-trip Hopper test](reports/hopper-hold-protocol.md) asks whether suppressing either of two neurons makes the robot travel farther in the same time. Both did. [The individual comparisons](reports/experiments/hopper-hold/experiment.md) show that some other neurons had even larger effects. A separate intervention found that [a brief response hidden by regular sampling](docs/activity-sampling.md) reached the motors. [Run the comparison](docs/hopper-holds.md).

The [Goodfire study](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) and [companion essay](https://already-clean.goodfire.com/) motivate studying the network's own neurons. [Network Dissection](https://arxiv.org/pdf/1704.05796#page=5) motivates rotations. [Wang et al.](https://proceedings.mlr.press/v229/wang23c/wang23c.pdf#page=18) and [Rush et al.](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1324404/full) provide precedents for interpretable rules and interventions in locomotion.

Read the [literature review](reports/literature-review.md), [current methods](reports/state-of-the-art-review.md), [standardized methods](reports/standardized-methods-review.md) and [project plan](reports/plan.md).

## Research milestones

The [implementation review](reports/reviews/02-code.md) records issues found before running the policy. The [Hub archive](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) mirrors versioned study files. Maintainers can reproduce a release from a merged main branch with `uv run python scripts/release.py` and an authenticated Hugging Face CLI.

- [x] Publish the protocol and implement the first Ant experiment.
- [x] Verify the corrected actor against Farama, test perturbations and run the local Qwen engineering pilot.
- [x] Recompute discovery and validation after the [numerical correction](reports/amendment-01.md).
- [x] Finish Qwen descriptions and test the independent local Gemma reader on known rules. Calibration failed.
- [x] Freeze Ant discovery and verify the complete matched goal-use test.
- [x] Complete the locked Ant neuron comparisons and sensitivity tests.
- [x] Evaluate each of the remaining [pretrained controllers](reports/runs.md).
- [x] Compare circuit replacements on fresh starts in the [shallow MountainCar](reports/experiments/ars-circuit/experiment.md).
- [ ] Test paths between hidden layers in the deeper MountainCar, then continue through the remaining agents and return to Ant.
