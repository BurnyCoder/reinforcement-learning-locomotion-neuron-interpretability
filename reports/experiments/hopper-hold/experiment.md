<!-- run-record -->
# Hopper from reset to the end of the trip

[Protocol](../../hopper-hold-protocol.md) · [Raw records](../../../results/hopper-hold/) · [Reproduction](../../../docs/hopper-holds.md) · [Review](../../reviews/34-hopper-holds.md)

We compared 38 branches on each of 64 fresh starts, recording 2,390,808 decisions. Speed is net forward distance divided by the scheduled 8.00 seconds. Distance stops accumulating after a fall. Peer controls suppress a different matched neuron for the full trip. Dense controls draw a direction per body and keep it fixed, matching the magnitude of the candidate's suppression at the current state.

| Arm | Speed | Return | Falls | RMS edit | Negative |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1.4096 | 2409.1 | 0/64 | 0.000 | 0.0% |
| Sham | 1.4096 | 2409.1 | 0/64 | 0.000 | 0.0% |
| Grid only | 1.4096 | 2409.1 | 0/64 | 0.000 | 0.0% |
| Burst unit | 1.4104 | 2409.9 | 0/64 | 0.018 | 0.0% |
| L0 U77 | 1.4744 | 2473.9 | 0/64 | 0.869 | 0.0% |
| Peers L0 | 1.3925 | 2392.1 | 0/512 | 0.734 | 0.0% |
| Dense L0 | 1.3327 | 2282.3 | 45/512 | 0.888 | 56.7% |
| L1 U233 | 1.5075 | 2507.0 | 0/64 | 0.686 | 0.0% |
| Peers L1 | 1.4112 | 2380.2 | 25/512 | 0.564 | 0.0% |
| Dense L1 | 1.4009 | 2400.4 | 0/512 | 0.669 | 53.0% |

RMS edit is the root mean square hidden displacement over actual decisions. Negative is the fraction with a negative response after the edit, which cannot occur naturally after rectification. Pooled control counts are descriptive. Resampling gives each start equal weight.

| Contrast | Mean | Low | High | Lower | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 vs original | +0.0648 | +0.0625 | +0.0671 | +0.0619 | 0.03 |
| L0 vs peers | +0.0818 | +0.0809 | +0.0828 | +0.0806 | 0.00 |
| L0 vs dense | +0.1417 | +0.1149 | +0.1689 | +0.1093 | 0.00 |
| L1 vs original | +0.0979 | +0.0955 | +0.1002 | +0.0951 | 0.03 |
| L1 vs peers | +0.0963 | +0.0817 | +0.1117 | +0.0784 | 0.00 |
| L1 vs dense | +0.1067 | +0.0991 | +0.1140 | +0.0974 | 0.00 |

Low and high give the paired 95% interval. Lower is the simultaneous one-sided limit with Bonferroni correction across the six comparisons. Each limit must exceed its margin. L0 U77 passed all three speed comparisons without a new fall. L1 U233 passed all three speed comparisons without a new fall.

Changes in mean speed relative to intact were L0 U77 +4.6% and L1 U233 +6.9%. The tests compare against control averages. Individual controls also improved speed. Suppressing any one of L0 U42, L1 U169, L1 U198 beat the selected neuron in the same layer on every start.

This breakdown was added after examining the registered comparisons. Faster counts the starts on which the individual control beat its layer's candidate. Falls reduce the distance estimate.

| Control | Speed | Faster | Falls |
| --- | ---: | ---: | ---: |
| L0 U134 | 1.4044 | 0 | 0 |
| L0 U44 | 1.3571 | 0 | 0 |
| L0 U42 | 1.5986 | 64 | 0 |
| L0 U26 | 1.2739 | 0 | 0 |
| L0 U113 | 1.3947 | 0 | 0 |
| L0 U65 | 1.4123 | 0 | 0 |
| L0 U61 | 1.3882 | 0 | 0 |
| L0 U213 | 1.3108 | 0 | 0 |
| L1 U191 | 1.4090 | 0 | 0 |
| L1 U67 | 1.4431 | 0 | 0 |
| L1 U169 | 1.5328 | 64 | 0 |
| L1 U198 | 1.5779 | 64 | 0 |
| L1 U104 | 1.3942 | 0 | 0 |
| L1 U232 | 1.0192 | 1 | 25 |
| L1 U234 | 1.4750 | 0 | 0 |
| L1 U69 | 1.4389 | 0 | 0 |

Silencing L1 U172 throughout the trip changed a bounded motor command on 64 of 64 starts. Silencing it only at the scheduled sampling times changed a command on 0 of 64. The secondary prediction passed. These counts concern command differences, regardless of whether movement improved.

First differences occurred between decision indices 6 and 7. Full suppression of the burst increased speed on 32 of 64 starts.

Read from the top down. Teal uses the original policy. Purple adds a change in a fixed random direction. Orange holds L1 U233 at zero from the first decision. Each row has the same starting body, scale and clock. Follow the white torso markers against the vertical lines. By 8.00 seconds, teal had travelled 11.30 units, purple 11.30 and orange 12.08. All three finished upright. This is start 047, closest to the median change for this neuron. The bottom numbers compare speed across all 64 starts. Purple shows just one of the random controls.

Independent replay of the distance calculation from reward and control costs agreed within 1.97e-11 units. All sham trajectories matched. The inference concerns one fixed policy and reset law.

The collection workers averaged 23.2% of CPU capacity and 4.7% of system memory. The physics runs used the CPU. Machine GPU usage includes concurrent workloads.

![Hopper speed replay](../../../docs/hopper-speed.gif)
<!-- end-run-record -->
