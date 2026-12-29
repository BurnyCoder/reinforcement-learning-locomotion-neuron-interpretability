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
