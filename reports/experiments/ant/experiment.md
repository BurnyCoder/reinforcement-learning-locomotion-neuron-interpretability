# One controller, two destinations

**Current version.** The [SB3 reference checks](../../../results/reference/) and [corrected study](../../../results/ant-sb3/) supersede the historical engineering data below. The [correction](../../amendment-01.md) kept the original weights and test threshold. The [comparison procedure](../../../docs/reference.md) uses the upstream implementation in its own simulator.

The experiment uses the [Farama actor](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py) without a maze planner. For the engineering pilot we replay the controller from multiple starting states, then test changes to one hidden value at a time. No policy parameters are optimized.

The [prospective protocol](../../preregistration.md) defines control selection, goal radius, statistical tests and horizons. See the [summary](../../summary.md) for generated estimates. The [reproduction guide](../../../docs/protocol.md) explains how to rerun the analysis.

The [natural pilot](../../../results/ant/pilot/) archives each original trajectory as a NumPy file and its four outcomes as JSON records. In the [steering pilot](../../../results/ant/steering/pilot/), the first four neurons per layer were fixed by index before simulation. Each pair uses a common restored body and separate targets, with self-replacement, whole-layer, zero, mean and equal-length random perturbation controls. These are replay checks only. The exploratory measured effects cannot be used to select hypotheses.
