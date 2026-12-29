# Reproducing PointMass direction tests

Use [the environment and checkpoint setup](transfer.md) and the [policy source record](../results/sources/transfer.json). PointMass uses the saved DDPG network and a compatible DeepMind Control Suite task. The [goal region](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.py) is fixed. The task rewards staying near the center with small control effort. The [protocol](../reports/point-hold-protocol.md) specifies how we test directions and [the review](../reports/reviews/22-point-holds.md) discusses interpretation.

## Verify the published measurements

From the repository root, an offline check reads only raw measurements, source digests and the recorded reset streams. Run the last check once the replication is available.

```powershell
uv run --frozen python scripts/audit_point_holds.py pilot
uv run --frozen python scripts/audit_point_holds.py screen
uv run --frozen python scripts/audit_point_holds.py replicate
uv run --frozen python run.py report
```

The [independent audit](../src/publication/point_audit.py) reconstructs the selection with direct counts of smaller and larger observations. It uses direct indexing for the paired bootstrap and computes angles by the normalized dot product. The main [estimator](../src/supplement/point_stats.py) instead uses frequency weights and a two-dimensional determinant. Both operate on the same recorded poses. This comparison checks the handling of geometry, pairing and numerical estimates. It provides no independent evidence about the controller's population of training seeds.

## Collect trajectories in a separate checkout

Start from [the first implementation](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/commit/20c713c7) or a later revision with the same frozen files, with no results under `results/point-hold`. Provide the [original discovery sample](../results/transfer/pointmass/discovery/sample.npz) and its [summary](../results/transfer/pointmass/discovery/summary.json). The [runner](../scripts/point_holds.py) binds source and observation hashes and refuses to replace completed phases. If a phase is interrupted, rerun it with identical inputs.

```powershell
uv run --frozen python scripts/measure.py point-hold pilot --jobs 2
uv run --frozen python scripts/measure.py point-hold screen --jobs 5
uv run --frozen python scripts/measure.py point-hold freeze
```

Check the pilot and screen. Archive the freeze before continuing. For the published results, use the public [frozen candidates](../results/point-hold/freeze.json). If the two eligible directions are absent, stop at the screen.

```powershell
uv run --frozen python scripts/measure.py point-hold replicate --jobs 5
```

Each [trajectory file](../src/supplement/point_paths.py) has a common unedited prefix. State row zero in every arm is the last pose in that prefix. An action at index k leads to the state at k plus one. The state contains position x, position y, velocity x and velocity y. Array `ids` uses global hidden indices. Each hold in replication is followed by the matched neurons and then the matched random directions in draw order. Only the latter copy the full signed dose trajectory from the target arm. The recorded maximum norm discrepancy checks the float32 implementation. The range flag covers both hidden layers, including responses downstream of earlier edits.

## Replay the matched paths

After the replication audit, run `uv run --frozen python scripts/point_movie.py` and `uv run --frozen python run.py report`. The [movie](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/point-directions.mp4) reads the [raw records](../results/point-hold/replicate/) without new model calls. The [coordinate transform](../src/publication/point_movie.py) follows the [Control Suite XML](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml). Both panels use the same scale. Vertical position increases upward. Each marker locates the center of the mass. Its display size distinguishes coincident traces. The gold target outline is to scale. The trace uses [Pillow](https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html) and the [same video encoder](../src/publication/film.py) as the Ant examples. The [receipt](../results/point-hold/movie.json) gives the timing, reset and image digests.

The start minimizes the sum of absolute deviations from both median projections. The film begins at intervention onset. The labels beneath it summarize the entire replication. Use the [explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#point-movie) to check the original, matched-neuron and matched-direction estimates. Per-start dots always refer to the unedited position.
