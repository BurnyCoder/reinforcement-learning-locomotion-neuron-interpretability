# Replay every Ant intervention shown in the gallery

[Open the replay viewer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html) · [Watch the original films](../README.md#steering-videos-by-strength-of-evidence) · [Check the recordings](../results/ant-replay/audit.json)

The films each show one start chosen for a typical movement. The viewer lets you choose any start from the main replication or the additional full-circle check. It uses the original body positions, including falls and misses. Changing the camera does not run the policy again.

[![The recorded crouch comparison at release, with the selected start highlighted in the distribution](replay-screen.png)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-crouch)

## A first comparison

Open the [hip example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-hip). Toggle **Release** and **+0.25 s**. The orange angle starts below teal and crosses above it. The highlighted column shows the angle at the displayed instant. The values immediately below the robots summarize the earlier hold. If a body has already arrived, its panel freezes and the later cell says **Ended**. See [both examples across starts](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/film-release.svg) and [how the readings were checked](../reports/reviews/38-ant-release.md).

Choose **Lower torso** and switch to the side camera. Orange spreads its legs and lowers its body. The camera follows horizontal travel. The ground stays at a fixed height for the side view. The numbers under the bodies show mean height over the hold, even when you pause at another time. Drag the timeline to see how quickly the low stance develops. Use **Play** to watch the robot walk again after release.

Now choose **Foot 1 lift**. The gold ring follows the same foot in each panel. In the [filmed start](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-foot), orange lifts that foot more on average. Change **Target directions** to **Full circle**. Select dots above and below zero and compare the paths. The [example links](../README.md#l1-u165--foot-1-lift) include both extremes and a trial closest to the median. Body poses also vary across starts. A reversal alone cannot isolate goal direction as the cause.

## Reading the evidence

The [new goal switch](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/goal-switch.html) restores exactly the same physical state for both targets. The top row places the target east and the bottom row places it south. Compare the edited body on the right with the original on the left. Keep the world frame fixed as you switch targets. Change the warm-up to see a different shared pose from the same body. The clock starts at the switch. [Raw recordings and controls](../reports/experiments/foot-goal/experiment.md) include all fresh bodies. This separate experiment leaves the earlier full-circle examples untouched. Run `uv run --isolated --no-project --with playwright python scripts/check_goal_switch.py` to verify local playback and reproduce the screen capture.

- **Time.** The opening frame shows release. Play from there to start at the initial pose. After seeking, Play resumes at the chosen point. A branch freezes at its first hit. A miss remains visible until the observation limit. Each frame corresponds to a recorded simulator decision. Playback never interpolates a pose.
- **Colors.** Teal is the original. Orange holds the named activation. Purple is the first matched random direction from the same start. The main test also used other random directions and matched neurons. The broad-direction check recorded just the original and the held neuron. The [arrival chart](video-evidence.md#time-to-goal) uses every random draw from the main test.
- **Coordinates.** All camera views use the original goal direction as screen right. The map has a fixed scale within a trial. Its square is the initial torso position. The disk is the target at the actual arrival radius. The arrow shows the torso's local X axis. A body can face one way and travel another.
- **Effect.** The vertical axis uses the sign chosen before replication. A positive value means the named motion increased in the proposed direction. For a lower stance, less progress, a rightward shift or a decrease in hip angle, this reverses the sign of the physical difference. Only the selected start is gold. Selectors and previous or next buttons also reach coincident dots.
- **Scope.** The title's verdict always refers to the [main path test](../reports/ant-clamp-protocol.md) or [main posture test](../reports/ant-posture-protocol.md). A selected start alone cannot establish that verdict. Full-circle trials are descriptive. No effect is a claim of a unique biological role or invariance across checkpoints.

## How it works

The [exporter](../src/publication/replay.py) restores each saved position vector in the [original Ant geometry](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). [MuJoCo's position calculation](https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-fwdposition) gives the torso and capsule transforms without stepping the dynamics. The warmup ends at the starting pose of each branch. The exporter includes that pose once. It packs the sphere center, distal endpoint of each capsule and torso arrow endpoints as signed coordinates with the [index](poses/index.json) scale. The [reader](replay.js) decodes them with [DataView](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/DataView/getInt16) and follows elapsed time with [requestAnimationFrame](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame). Slow displays can skip frames during playback. Drag the slider for individual decisions.

The [camera](replay-draw.js) uses orthographic projection and orders whole limb segments by depth. Overlapping segments, the arrow, markers and shadows are schematic. The original MP4s use MuJoCo's renderer. Display coordinates are rounded. All outcome labels use full-precision measurements from the [path](../results/ant-hold/replicate) and [posture](../results/ant-posture/replicate) records. The [review](../reports/reviews/31-ant-replay.md) describes the separate analytic check.

## Reproduce

After [installation](../README.md), regenerate all reports with `uv run --frozen python run.py report`. To verify the viewer independently, run these commands from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'src'
uv run --frozen python -m publication.replay_audit
uv run --frozen pytest -q tests/test_replay.py tests/test_replay_archive.py
uv run --frozen python scripts/dashboard.py
```

Open [the local viewer](http://127.0.0.1:18436/replay.html) or use another terminal to run `uv run --isolated --no-project --with playwright python scripts/check_replay.py` with Chrome installed. The [browser checks](../scripts/check_replay.py) write screenshots under `artifacts/`.

## A clip for each strength and warm-up

[Watch all four chapters](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-goal-switch.mp4) · [Recorded values and chapters](../results/foot-goal/film.json) · [Mean changes and controls](../reports/experiments/foot-goal/experiment.md)

Read across each row as the clock advances. The gold marker is always on the same anatomical foot, even as the body turns. The top and bottom rows have different targets. At the start of each chapter, the two originals and the two edited bodies share the same state. At the end, the robot is still under the intervention. There is no recovery segment. The clock stops at the last measurement and resets at the next chapter.

The first two chapters use twice the largest sampled activation. The last two use the sampled maximum. Within each pair, the first chapter prepares the pose by walking east and the second by walking south. The typical body was selected using the stronger intervention averaged over the two histories. The weaker change need not give the same sign. The [README guide](../README.md#l1-u165--foot-1-lift) links directly to the starts of all chapters.

Reproduce the silent video with Chrome, FFmpeg and ffprobe on the path. Run `uv --system-certs run --frozen --with playwright python scripts/goal_switch_movie.py` and then `uv run --frozen python run.py report`. [The renderer](../src/publication/goal_movie.py) uses [Playwright screenshots](https://playwright.dev/python/docs/screenshots) at the recorded decision times. Each chapter pauses for a second at both ends and plays at half speed between pauses. [FFmpeg](https://ffmpeg.org/ffmpeg-formats.html#framehash-1) checks that the joined film has the same decoded frames as the individual encodings. Fonts, browser builds and video encoders can affect pixels across machines.

For local playback tests keep the dashboard running as described above. It serves the byte ranges Chrome requests when seeking to another chapter. To test the deployment, append the [site URL](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/) to the command for `scripts/check_goal_switch.py`.
