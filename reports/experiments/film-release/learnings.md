# What a freeze frame can hide

The end of the orange hold restores the original controller. It does not reset a hip, erase momentum or move the body back onto the other path. The most useful comparison is to put the last held pose next to the first few unedited decisions. The [hip film](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-hip) shows a reversal of the joint angles’ order. Both robots move. Attributing the entire difference to motion of the orange hip would miss the movement in teal.

The [lateral example](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-left) has a near-median gap at release. Its next movement goes against the average. The [paired chart](experiment.md) shows where this happens. Choosing a typical value for one outcome gives no guarantee that a later outcome is typical too.

The terminal frame is a display convention. Inspect the [early arrival](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/replay.html?clip=ant-hip&set=replicate&start=25) and select the later time. Teal still appears on screen, but the table has no later measurement. Excluding that start from both columns keeps the paired comparison interpretable. It limits the population to runs observed through that instant. An early finish in purple leaves both measurements of interest available.

See the [comparison plan](../../../docs/video-evidence.md#what-happens-after-release) and [checks and limitations](../../reviews/38-ant-release.md).
