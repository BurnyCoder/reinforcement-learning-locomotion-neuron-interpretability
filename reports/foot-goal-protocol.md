# Does the target direction change the effect of holding Ant’s foot neuron?

Filed before generating the new bodies. This supplement follows the [earlier selection](ant-posture-protocol.md) and [full-circle replay](../docs/replay.md). The movement, neuron, foot and two axes are **post hoc choices**. The first target points along the original forward sector. We chose the second after observing that the [largest fall in mean tip height](../results/ant-posture/bearings/055.npz) occurred with a goal almost due south. The old starts contribute no observations here. This test cannot change the earlier rankings or rescue an unsuccessful primary test.

**Prediction.** Holding the [selected post-ReLU output](../results/ant-posture/freeze.json) at twice its discovery maximum produces a larger increase in mean height of foot 1 with the current target east than with it south. If only the starting posture accounted for the apparent difference, switching targets from identical states need not produce a difference. Opposite signs and an advantage over controls are stronger, separately testable predictions.

## Fixed design

Use the original deterministic Farama controller, weights, simulator and [branch code](../src/sustained/simulate.py). Use 64 body resets, the same count as the exploratory bearing series, for a focused follow-up. No interim selection, optional stopping, screening or model fitting. Use [seeds](../src/sustained/design.py) with split 8 and indices 0 through 63. Reject any body seed collision with earlier Ant natural, swap or hold streams or reserved circuit starts.

For each body, repeat the reset with two warm-up goals, east (+x) and south (−y), nine units from the starting coordinates in world axes. Run four unedited decisions. Save the integration state, cached torso and random states. Restore it for each current goal. Put that goal nine units east or south of the **current** body. Even a continuing goal is re-anchored. Check identical non-goal inputs, poses and solver states. Keep the chosen world target fixed to first arrival.

Cross both histories with both current goals, using the following arms in each cell.

- Original and zero-strength sham. Require exact identity at every command, pose and terminal flag.
- Hold L1 U165 at twice the sampled maximum. Repeat at the sampled maximum to check extrapolation descriptively.
- Hold each of the eight previous [matched peers](../results/ant-posture/freeze.json) at twice its own maximum.
- Use eight random directions in layer 1. Normalize successive Gaussian vectors of length 256 drawn with NumPy default_rng([20261229, 901, 8, body index, 101]). Reuse the vectors across histories and goals within body. Apply the full treatment’s signed change at each decision along each vector. As in the original comparison, use zero after its first hit. Check the delivered norm. Peer holds match level type, while directions match perturbation size up to termination.

Each branch runs for 40 decisions or to first hit, whichever comes first. Keep poor and unhealthy trajectories. No recovery or eventual-arrival claim. The outcome is mean world height above the plane of the bottom of the distal spherical end of leg 1, using [the original geometry](../src/posture/geometry.py) after each action. Extend the terminal pose only in that average. Retain the actual duration. Independently recompute tip heights with MuJoCo using the [body geometry](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). Disagreement above 1e−10 or failed integrity checks stops attribution.

## Analysis and decision

For each arm subtract the original outcome at the same warm-up and current goal. Average each control family within a cell, then average the two warm-ups equally. Let E and S be the resulting held-minus-original changes for east and south. The primary interaction is the body mean of **D = E − S**, in simulator length units. A nonpositive estimate contradicts the directional prediction. An interval crossing zero leaves the direction unresolved.

Use one [paired percentile bootstrap](standardized-methods-review.md#interaction-between-a-goal-and-a-hold) sample matrix from NumPy default_rng([20261229, 901, 8, 999]), 10,000 rows of 64 body indices, sampled uniformly with replacement. Report ordinary two-sided 95% intervals and simultaneous one-sided lower bounds at quantile 0.05/5 for the five planned contrasts D, E, −S, D minus mean peer interaction and D minus mean random interaction. Support the directional prediction only if the adjusted D bound exceeds zero. Call it a reversal of mean effects only if D and both sign bounds pass. Claim an advantage over both controls only if D and both advantages pass. These are approximate family-wise bounds for this fixed controller and design.

Show the two warm-up strata, paired sign counts, sampled-maximum comparison, other feet, torso, stability, observed range violations and perturbation sizes descriptively. For a replay choose the lowest index minimizing absolute distance from the median body D and display both histories, without requiring the example to agree with the mean. Different current goals may change the natural activation, effect size of a clamp and subsequent feedback. A difference does not identify a goal detector, an exclusive foot pathway, or movement at other angles.
