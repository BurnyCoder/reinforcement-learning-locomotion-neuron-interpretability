<!-- run-record -->
# What happens after the Ant edit ends?

[Video guide](../../../README.md#how-to-watch-the-ant-clips) · [Path records](../../../results/ant-hold/replicate/) · [Posture records](../../../results/ant-posture/replicate/) · [Independent check](../../reviews/38-ant-release.md) · [Lessons](learnings.md)

Each entry compares orange with teal on the same starts. Release and Later give mean orange minus teal, at release and a quarter-second later in the main test. A negative gap means lower, less forward, farther right or more clockwise for the corresponding measurement. Height and travel use simulator units. Inversion uses percentage points (pp). Change is the later gap minus the gap at release.

[![Each dot is a paired start. Gold marks the hip reversal and leftward path shown in the films.](../../../docs/film-release.svg)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/film-release.svg)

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

[How the snapshots were measured](../../../docs/video-evidence.md#what-happens-after-release)
<!-- end-run-record -->
