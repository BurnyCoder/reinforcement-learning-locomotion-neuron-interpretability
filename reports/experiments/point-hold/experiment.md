<!-- run-record -->
# PointMass direction tests

[Protocol](../../point-hold-protocol.md) · [Raw records](../../../results/point-hold/) · [Review](../../reviews/22-point-holds.md) · [Reproduction](../../../docs/point-holds.md)

The trained controller tries to stay near the origin. A large displacement can show causal influence while harming task performance. We let the controller run for 250 decisions and hold one rectified output at its discovery maximum for 80 decisions. The screen stops there. Replication includes 120 further decisions without the intervention. Each decision spans 0.02 simulated seconds. On 2 new pilot starts, restoration and reinsertion at both layers matched the original states and actions exactly across 1,600 commands including the unmodified arms.

The screen examined 500 units on 16 further starts. We ranked nonconstant units by the length of the average shift from the unedited position minus the root mean square distance to that average. The next direction must be at least a right angle from the first. The table gives screen means and the frozen direction of projection. Selection can inflate both effect sizes and separation.

| Unit | Held value | Shift x | Shift y | Axis x | Axis y | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 U142 | 6.4223 | +0.13040 | +0.12990 | +0.70845 | +0.70576 | +0.18243 |
| L1 U18 | 12.2385 | +0.01549 | -0.09882 | +0.15490 | -0.98793 | +0.09935 |

The choice is frozen. The screen alone supplies no replication evidence.
<!-- end-run-record -->
