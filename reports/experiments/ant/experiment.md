# One controller, two destinations

**Current version.** The [SB3 reference checks](../../../results/reference/) and [corrected study](../../../results/ant-sb3/) supersede the historical engineering data below. The [correction](../../amendment-01.md) kept the original weights and test threshold. The [comparison procedure](../../../docs/reference.md) uses the upstream implementation in its own simulator.

The [downloadable controller](https://huggingface.co/BurnyCoder/GoalReachAnt) includes the complete upstream archive and a deterministic export. The [Hub check](../../../results/reference/hub-download.json) compares this export on all executed actions from the corrected pilot, without reusing the historical action count. A separate simulation checks the first arrival.

The [writer audit](../../../src/publication/audit.py) reconstructs the prompts from the recorded discovery sample and verifies disjoint reset streams without opening any held-out outcomes. [Initial results](../../../results/ant-sb3/audit/writer-640.json) also include the reader context stress check. The [summary](../../summary.md) explains why tied rank bands and missing response variation matter.

The [complete native inventory audit](../../../results/ant-sb3/audit/writer-1024.json) precedes comparison with the rotated features. Each neuron received one answer with the requested fields. Some answers exceeded the word limit. All are retained, including the discovery-constant neurons. The [goal-control timeline](diagnostics.md) independently checks the signs of the recorded displacements in both directions. Inspect [the timeline](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#response) with the response intervals and the paired difference side by side.

The [natural discovery](../../../results/ant-sb3/discovery/summary.json) and [validation](../../../results/ant-sb3/validation/summary.json) samples were regenerated after the correction. These trajectories include time-zero hits and capped misses. The [simulator replay](../../../docs/ant.gif) shows the original controlled body at recorded positions and angles. No policy fitting was performed.

The experiment uses the [Farama actor](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/train_ant.py) without a maze planner. For the engineering pilot we replay the controller from multiple starting states, then test changes to one hidden value at a time. No policy parameters are optimized.

The [prospective protocol](../../preregistration.md) defines control selection, goal radius, statistical tests and horizons. See the [summary](../../summary.md) for generated estimates. The [reproduction guide](../../../docs/protocol.md) explains how to rerun the analysis.

The [natural pilot](../../../results/ant/pilot/) archives each original trajectory as a NumPy file and its four outcomes as JSON records. In the [steering pilot](../../../results/ant/steering/pilot/), the first four neurons per layer were fixed by index before simulation. Each pair uses a common restored body and separate targets, with self-replacement, whole-layer, zero, mean and equal-length random perturbation controls. These are replay checks only. The exploratory measured effects cannot be used to select hypotheses.
