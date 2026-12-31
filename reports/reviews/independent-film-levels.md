# Ant film levels and clocks

The hold levels match the [path](../ant-clamp-protocol.md) and [posture](../ant-posture-protocol.md) protocols. **Maximum means the largest response in the discovery sample.** For 7 of the 10 filmed neurons an unmodified discovery trip reached a higher value between sampled observations. Both doubled levels still exceed their respective full discovery maxima. This observation concerns these recorded trips only.

The [calculation](../../scripts/verify_film_levels.py) recovered the sampled observations from [original trips](../../results/ant-sb3/discovery/trips/) and compared all 7,470 [sampled rows](../../results/ant-sb3/discovery/sample.npz) with the full set of 16,616 recorded rows. Both include the initial observation for starts already at the target. The percentile uses equal weight per trip. Clip order follows the [viewer](../../docs/poses/index.json). The final column links to a trip reaching the full maximum.

| Film | Neuron | Hold rule | Held | Sample maximum | Full maximum | Trip |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [ant-crouch](../../docs/ant-crouch.mp4) | L1 U229 | maximum | 26.1761 | 26.1761 | 34.4358 | [251](../../results/ant-sb3/discovery/trips/0251.npz) |
| [ant-hip](../../docs/ant-hip.mp4) | L2 U104 | maximum | 26.2838 | 26.2838 | 26.2838 | [222](../../results/ant-sb3/discovery/trips/0222.npz) |
| [ant-delay](../../docs/ant-delay.mp4) | L1 U3 | maximum | 25.5171 | 25.5171 | 26.0891 | [81](../../results/ant-sb3/discovery/trips/0081.npz) |
| [ant-lean](../../docs/ant-lean.mp4) | L2 U250 | twice maximum | 24.2025 | 12.1013 | 15.6138 | [39](../../results/ant-sb3/discovery/trips/0039.npz) |
| [ant-left](../../docs/ant-left.mp4) | L2 U41 | maximum | 34.7749 | 34.7749 | 41.9039 | [239](../../results/ant-sb3/discovery/trips/0239.npz) |
| [ant-rotation](../../docs/ant-rotation.mp4) | L3 U34 | maximum | 20.3753 | 20.3753 | 23.0583 | [21](../../results/ant-sb3/discovery/trips/0021.npz) |
| [ant-sideways](../../docs/ant-sideways.mp4) | L0 U217 | maximum | 5.5301 | 5.5301 | 6.2640 | [239](../../results/ant-sb3/discovery/trips/0239.npz) |
| [ant-foot](../../docs/ant-foot.mp4) | L1 U165 | twice maximum | 24.6173 | 12.3086 | 12.8627 | [111](../../results/ant-sb3/discovery/trips/0111.npz) |
| [ant-spring](../../docs/ant-spring.mp4) | L2 U182 | 99.5th percentile | 8.3288 | 13.4312 | 13.4312 | [209](../../results/ant-sb3/discovery/trips/0209.npz) |
| [ant-inversion](../../docs/ant-inversion.mp4) | L0 U21 | maximum | 2.6013 | 2.6013 | 2.6013 | [154](../../results/ant-sb3/discovery/trips/0154.npz) |

## What the media checks establish

The [path](../../results/ant-hold/movies.json) and [posture](../../results/ant-posture/movies.json) manifests match the GIF, MP4, PNG and selected trial bytes. Each start is nearest its viewer distribution’s median effect. Original, random and held trajectories match the recorded panel lengths and arrival flags. Adding the saved change to each pre-edit response recovers the intended level throughout each filmed hold.

The [highlight reel](../../results/ant-posture/highlights.json) combines 8 passing clips over 82.3 seconds. Frame counts and chapter times agree with the recorded half-speed playback. The checks use metadata and file digests. They do not decode pixels or establish the scientific effect from the selected clips.

Run `uv run --frozen python scripts/verify_film_levels.py` from the repository root to regenerate this table and the [per-panel records](../../results/independent/film_levels.json).
