# Controller replay measurements

[Interpretation](independent-controller-replays.md) · [Replay records](../../results/independent/controller_replays.json) · [Supplementary checks](../../results/independent/controller_controls.json)

## CPU pilot

Ant uses two sets of goals with the same initial body states. Only the independent goal stream has saved study trajectories. The maximum difference covers both streams. Restored steps count additional unchanged transitions from a moving state.

| Controller | Starts | Decisions | Restored steps | Max motor difference |
| --- | ---: | ---: | ---: | ---: |
| ant independent | 32 | 2306 | 155 | 0 |
| ant coupled | 32 | 2360 | 155 | 0 |
| car-ars pilot | 3 | 823 | 15 | 0 |
| car-ppo pilot | 3 | 1083 | 15 | 0 |
| pointmass pilot | 3 | 3000 | 15 | 0 |
| swimmer pilot | 3 | 3000 | 15 | 0 |
| hopper pilot | 3 | 3000 | 15 | 0 |
| walker pilot | 3 | 3618 | 15 | 0 |

Ant whole-layer swaps reproduced donor commands in 124 comparisons. The maximum difference was 0.

The retired implementation exceeded the 1e-06 motor tolerance on 34 of 2293 decisions. Maximum absolute error was 3.159046e-06 for the retired implementation and 0 for the corrected one on the same inputs.

## Post hoc sensitivity checks

The held-out Ant arrival advantage was 95.31 percentage points (256 pairs, 256 distinct donors, 0 self-assignments). The conservative 95% interval allowing for goal reuse was [69.85, 100.00] percentage points.

Every one of the original actor’s 13143 held-out steps received the unit bonus, including 78 steps flagged as unhealthy.

The table compares the original actor with each pilot control. Survival means reaching the step limit without falling. Swimmer cannot fall by design.

| Task | Control | Pairs | Mean speed gain (units/s) | Survival wins | Losses | Survival gain (pp) | Simultaneous lower 95% bound (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hopper | zero | 32 | +1.45227 | 32 | 0 | 100.00 | 78.22 |
| hopper | random | 32 | +1.61550 | 32 | 0 | 100.00 | 78.22 |
| swimmer | zero | 32 | +0.27200 | 0 | 0 | 0.00 | N/A |
| swimmer | random | 32 | +0.27252 | 0 | 0 | 0.00 | N/A |
