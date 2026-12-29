# Reproducing the sustained Ant experiment

Use the project's original frozen environment and local `MODEL_DIR` setting. [The protocol](../reports/ant-clamp-protocol.md) specifies how we choose a value, a neuron and a representative start. The [checkpoint is public](https://huggingface.co/BurnyCoder/GoalReachAnt). The [loader](../src/locomotion/checkpoint.py) verifies the archive and policy bytes before inference.

Run the following phases individually from the repository root. For a fresh rerun, use the pre-screen commit or a separate copy of the experiment without the later `results/ant-hold` directory. Preserve all original discovery data. Never overwrite an existing lock.

```powershell
uv sync --frozen
uv run --frozen pytest -q tests/test_sustained.py
uv run --frozen python scripts/measure.py holds pilot --jobs 2
uv run --frozen python scripts/measure.py holds screen --jobs 6
uv run --frozen python scripts/measure.py holds freeze
```

Archive `results/ant-hold/freeze.json` and the screen before continuing. The test checks the full screen, level definitions, selection and source code against the manifest.

```powershell
uv run --frozen python scripts/measure.py holds replicate --jobs 6
uv run --frozen python scripts/measure.py holds bearings --jobs 6
```

[Work items](../src/sustained/experiment.py) are independent screen blocks or whole starts, each in an atomic NumPy archive. Running an interrupted phase again uses only compatible records. The CPU workers use one PyTorch thread each to preserve the operation order of the verified Ant implementation. Each phase records aggregate system and worker usage alongside the trial archives. The [local dashboard](http://127.0.0.1:18436/) shows completed blocks as they arrive.

## Reading the files

- [Sampling and geometry](../src/sustained/design.py) derive equal-trip activation quantiles, goal-frame motion, health flags, candidate ranks and matched peers. The stored pose vector starts with world position, then a scalar-first torso quaternion, joint coordinates and generalized velocity.
- [Simulation](../src/sustained/simulate.py) restores a common state and controls one value of one post-ReLU vector. The signed change and realized norm are in activation units. A random direction stays fixed for the duration of a hold. Its amplitude follows the treated branch on the same reset.
- Each screen block stores the unedited reference and one row per neuron and clamp level in neuron-major order. Test records contain named arms, outcomes, and the complete trajectory for each original, full treatment and first matched random direction. The `warm` prefix ends at the starting pose of each branch. The first state precedes the first command. State arrays have one extra row for the actual terminal pose. A movie freezes a completed trial there.
- [Analysis](../src/sustained/statistics.py) forms the paired effect before averaging. A positive signed effect means movement in the direction selected in the screen. The raw `pose` vector contains left displacement, yaw change in degrees, and negative forward displacement. Keep the third sign convention in mind. The `outside` flag checks whether any coordinate in the intervention layer is outside its original discovery range on that step. It can also fire on an unchanged response. A value within the range of each coordinate does not establish a typical joint state.

The original short goal-swap comparison is unchanged. The new interventions keep the actual target fixed. A directional effect applies to a particular tested pose distribution and time window. A claim about what the agent normally represents needs additional evidence.

## Replay the films

[Watch in the explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#films) or open the [lateral](ant-sideways.mp4), [turning](ant-rotation.mp4) and [slowing](ant-delay.mp4) MP4 files directly. The [manifest](../results/ant-hold/movies.json) identifies each selected start, stop times in decisions, all filenames, checksums and frame counts. Teal shows the original controller. Purple shows the first randomly chosen direction in activation space, matched by stepwise perturbation length. Orange holds the chosen scalar. In the top view a shift toward the right relative to the original target direction moves downward. A rightward screen position indicates more forward progress. The gold arrow on each body tracks the torso's local x axis.

From a checkout containing the completed records, install [FFmpeg and ffprobe](https://ffmpeg.org/download.html), enable an OpenGL context for MuJoCo, and run these commands. The first checks the records. The second runs the movie renderer. The last rebuilds the README tables, plots, paper, explorer data and experiment reports from those records. The rendering and checks require no policy or LLM calls.

```powershell
uv run --frozen python scripts/audit_holds.py
uv run --frozen python scripts/hold_movies.py
uv run --frozen python run.py report
```

The [renderer](../src/publication/hold_scene.py) sets every position and velocity and calls [MuJoCo's forward calculation](https://mujoco.readthedocs.io/en/2.3.7/programming/visualization.html) before rendering. No transition is simulated for these films. Camera orientation stays fixed within each film, while camera position follows the body. The map uses the original displacement along and across the start-to-goal axis, with identical horizontal and vertical units. The cameras share simulation time. A finished arm freezes at its first hit.

The [video encoder](../src/publication/film.py) uses [FFmpeg](https://ffmpeg.org/ffmpeg-filters.html#palettegen) and keeps every sampled state. Each pose appears twice in the half-speed MP4 and once for the same total duration in the GIF. [The overlay](../src/publication/hold_layout.py) reports the change since the common intervention point, then keeps the release measurement visible during recovery. The camera images, map and distances continue to update. [The paper](../reports/paper.pdf) uses the lossless release frame. Hardware, fonts and encoder versions may affect pixels or compression. Compare state arrays, example selection and measured outcomes for reproducibility.

To check local playback, start `uv run --frozen python scripts/dashboard.py`. In another terminal run `uv --system-certs run --isolated --no-project --with playwright python scripts/check_films.py` with Chrome installed. The test seeks to the [release time](https://developer.mozilla.org/en-US/docs/Web/API/HTMLMediaElement/currentTime), starts real playback, switches interventions and checks the corresponding inventory record. The local server supports [byte ranges](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Range_requests) for those published MP4s.
