# Check a seemingly constant neuron

A fitted rule uses a subset of the recorded states. This audit asks whether a response that was constant on those states ever departed from that value in the full recordings. It uses no new policy calls. Read the [design and limits](../reports/reviews/29-constant-responses.md) and [measured counts](../reports/experiments/activity-sampling/experiment.md).

Use the project’s frozen environment. The Ant and MountainCar files are in the repository. For other completed policies, restore [the full actor archives](transfer.md) before recomputing. For example, from a clone with PointMass and Swimmer results, run

```powershell
uv run --frozen python scripts/traces.py fetch pointmass discovery validation test
uv run --frozen python scripts/traces.py fetch swimmer discovery validation test
uv run --frozen python scripts/traces.py fetch hopper discovery validation test
uv run --frozen python scripts/traces.py fetch walker discovery validation test
uv run --frozen python scripts/audit_activity.py ant-sb3 car-ars car-ppo pointmass swimmer hopper walker
uv run --frozen python run.py report
```

Append any later completed controller keys after restoring their archives. Rebuilding the report alone uses the [stored audit](../results/activity-sampling/) and the compact samples. The script rechecks the full recordings. It requires the complete test split. Never run it to choose hypotheses for that split.

Each file lists layer and neuron pairs in `units` and their sampled discovery values in `reference`. The same array index locates that unit in every split. In `first_change`, a pair gives the original start and the zero-based frame within its actor file. Null means no recorded departure. The `different` count uses all observations and `trips` counts starts with a departure. The `varying` flag records whether the response took more than one value inside the split. A split can be entirely constant at a different value. Frame counts describe recorded activity, while the registered analysis weights trips equally.

In [the explorer](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#inventory), choose a discovery-constant Ant unit such as L3 U166. Its inventory card reports the number of departures and observations for each split. The same check appears for audited transfer units in the [policy selector](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#transfer).

## What the grid missed

![Bar charts of test activity in Hopper between sampled decision indices](hopper-activity.svg)

Follow the row for L1 U172 from the first orange line to the next. The high bars fall entirely between those lines. The [examples sent to Qwen](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/?example=hopper.428#rule-fields) consequently miss the burst. Here “active” means a positive hidden response. The plots count trips at each decision, regardless of the response magnitude. They share the same horizontal and vertical scales. The last column counts later active frames, including repeat frames on the same trip.

The [timing records](../results/activity-sampling/) give each changed unit's index in the fixed roster, every pair of decision index and count in `hits`, the total in the first open interval in `first_gap`, and the second sampled index and trip counts in `gaps`. The `grid` field counts trips with any sampled departure. The `random` field gives the conditional expected number with a departure under a uniform interior sample with both endpoints retained. The [audit](../reports/reviews/29-constant-responses.md#when-did-the-sampling-grid-miss-changes) gives the formula and selection limits.
