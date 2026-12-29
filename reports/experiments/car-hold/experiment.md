<!-- run-record -->
# MountainCar ARS · sustained interventions

[Protocol](../../car-hold-protocol.md) · [Raw records](../../../results/car-hold/) · [Review](../../reviews/20-car-hold.md)

The ARS controller already showed slower arrivals when unit 8 was kept at zero. Replaying both directions on 127 matched starts reproduced the original and suppressed runs at all previously recorded checkpoints. Independent dynamics checks covered 69,142 commands. The mean delay was 41.31 decisions. The median over individual recipients was 12.0. The large difference between these summaries indicates that the effect varied substantially.

The additional exploratory study compared continuous suppression with zeroing 8 previously matched neurons in turn and changing the layer along fixed random directions. Each random change replays the signed size of the full suppression at that decision, then stops at the end of that tape. Control draws were averaged within recipient and the two recipients within start.

| Arm | Steps | Arrival | Outside | Delay | Low | High |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Held zero | 156.76 | 100.0% | 0.5% | — | — | — |
| Original | 115.45 | 100.0% | 0.1% | +41.31 | +34.35 | +48.19 |
| Other neurons | 127.75 | 100.0% | 0.2% | +29.01 | +23.25 | +34.81 |
| Random directions | 124.69 | 100.0% | 72.7% | +32.07 | +26.45 | +37.68 |

After averaging the two visits for each start, the respective median delays and fractions of starts with positive delay were +38.00 and 84.3% against the original, +15.31 and 79.5% against other units, +25.94 and 78.0% against random directions.

Delay subtracts each arm’s remaining decisions from those under suppression. Low and high give paired 95% limits. Outside counts steps with at least one hidden coordinate beyond its discovery range. All arms reached the flag. These comparisons are conditional on finding paired visits.

[![Start 5, recipient 0. This example is closest to the median delay across all recipients. The extra 12 decisions illustrate a single trip.](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.png)](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/car-ars.mp4)

[Paired outcomes and trajectory hashes](https://github.com/BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability/blob/main/results/car-hold/controls/summary.json)
<!-- end-run-record -->
