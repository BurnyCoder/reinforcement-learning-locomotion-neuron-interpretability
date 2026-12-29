# One controller, two destinations

The experiment uses the [Farama actor](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py) without a maze planner. For the engineering pilot we replay the controller from multiple starting states, then test changes to one hidden value at a time. No policy parameters are optimized.

The [prospective protocol](../../preregistration.md) defines control selection, goal radius, statistical tests and horizons. See the [summary](../../summary.md) for generated estimates. The [reproduction guide](../../../docs/protocol.md) explains how to rerun the analysis.
