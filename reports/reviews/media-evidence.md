# Visual evidence from the archived release

The [media inventory](../../results/cpu-release/media.json) records every tracked PNG, SVG, GIF and MP4 under `docs`. Each file decoded or imported successfully. Every released MP4 has a matching manifest. The [highlights](../../results/ant-posture/highlights.json) reproduce the decoded source frames in order, and the [goal-switch film](../../results/foot-goal/film.json) matches its recorded digest of decoded frames.

## What “maximum” means in the films

The [path](../../results/ant-hold/freeze.json) and [posture](../../results/ant-posture/freeze.json) interventions used the [sampled discovery states](../../results/ant-sb3/discovery/sample.npz). The [complete discovery recordings](../../results/ant-sb3/discovery/trips/) include decisions omitted from this sample. For several neurons, those decisions contain larger peaks. The higher foot and torso-tilt settings exceeded even the complete discovery peaks. The hip and inversion settings matched their complete discovery peaks.

The inventory's `discovery.edits` gives the held value, sampled peak and complete peak for each selected neuron. The [screen protocol](../ant-posture-protocol.md#screen-levels-and-frozen-selection) explains why a scalar inside the observed range can still yield an unusual combination of activations. None of these comparisons determines a theoretical maximum or establishes the neuron's usual function.

## How to reproduce

With Git, FFmpeg and ffprobe on the path, run `uv run --frozen python scripts/recheck_media.py`. The [checker](../../scripts/recheck_media.py) uses [software decoding](https://ffmpeg.org/ffmpeg.html#Advanced-Video-options) and [frame hashes](https://ffmpeg.org/ffmpeg-formats.html#framehash-1) for moving images, [Pillow](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.load) for PNGs and GIFs, and an in-memory [Typst import](https://typst.app/docs/reference/visualize/image/) for SVGs. No source media are rewritten.

The [path](../../results/ant-hold/movies.json), [posture](../../results/ant-posture/movies.json), [car](../../results/car-hold/movie.json), [circuit](../../results/ars-circuit/movie.json), [Hopper](../../results/hopper-hold/movie.json) and [PointMass](../../results/point-hold/movie.json) records supply file hashes, video dimensions, timing and links to trajectories where available. GIFs and MP4s may have different frame rates while sharing the same playback duration.

File integrity and frame order cannot establish the correctness of a caption or how representative an example is. See the [independent paired comparisons and illustration checks](hold-evidence.md) for the numerical evidence and the tie-breaking discrepancy.
