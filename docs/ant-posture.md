# Reproducing the additional Ant films

Use the [main setup](../README.md) with the pinned actor, original discovery sample and [prior selection](../results/ant-hold/freeze.json). The [protocol](../reports/ant-posture-protocol.md) specifies how trial IDs, activation levels, outcomes and illustrative examples are fixed.

Use a separate checkout with [the input data](https://huggingface.co/datasets/BurnyCoder/locomotion-neuron-interpretability) and a fresh results/ant-posture directory to reproduce the experiment. Completed phases and altered code are rejected. An interrupted phase can resume its own matching blocks. Record the frozen file before replication. Never replace an archived result to retry a disappointing selection.

```powershell
uv run --frozen python scripts/measure.py posture pilot --jobs 2
uv run --frozen python scripts/measure.py posture screen --jobs 5
uv run --frozen python scripts/measure.py posture freeze
uv run --frozen python scripts/measure.py posture replicate --jobs 5
uv run --frozen python scripts/measure.py posture bearings --jobs 5
```

[The runner](../src/posture/run.py) records input hashes and timings. In every [paired archive](../src/posture/trials.py), names gives the arm order. Warm holds the common path through the last pre-intervention pose. Qpos stores every post-command position and orientation through the hold, extending a terminal pose only for the fixed-horizon statistic. Commands after first arrival are padding. Use steps to exclude them. Full movie states include the pre-hold pose and all velocities. The peer and random contrasts average the draws within each start before [resampling](../src/posture/statistics.py).

## Replay the films

After freezing, run `uv run --frozen python scripts/audit_posture.py screen`. After each recorded comparison run the same command with `replicate` or `bearings`. The audits use [MuJoCo forward kinematics](https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-fwdposition), the measured robot poses and independent resampling. The analysis retains failed comparisons and first arrivals.

To regenerate all formats from the verified records, use `uv run --frozen python scripts/posture_movies.py` with FFmpeg, ffprobe and an OpenGL context available. Then use `uv run --frozen python run.py report` to update the explorer, README, summary and paper. Replay reads physical poses from disk. It neither samples a policy nor advances the simulator. The [camera](../src/publication/hold_scene.py) projects the selected limb into a visible ring, including when another part of the body occludes the joint. The right-hand estimate for the shown start summarizes the entire intervention and stays fixed throughout the movie. Only the curves on the left reveal measurements one frame at a time.

For the [chaptered Ant movie](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/ant-highlights.mp4), keep the [earlier clips](../results/ant-hold/movies.json) and run `uv run --frozen python scripts/ant_highlights.py` between rendering and reporting. The [assembler](../src/publication/highlights.py) reads both replication records and includes every passing neuron in [the same evidence order as the README](video-evidence.md). It uses FFmpeg's [concat demuxer](https://ffmpeg.org/ffmpeg-formats.html#concat-1), [chapter metadata](https://ffmpeg.org/ffmpeg-formats.html#Metadata-1) and [framehash](https://ffmpeg.org/ffmpeg-formats.html#framehash-1). It checks each decoded video frame against the source in order, even when adjacent frames match. The [receipt](../results/ant-posture/highlights.json) lists chapter offsets in milliseconds, source digests and the verified frame count. The individual films include the two unsuccessful tests as well.
