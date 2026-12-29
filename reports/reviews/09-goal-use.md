# Review of the locked GoalReachAnt trial comparison

## What the evidence supports

The [complete test](../../results/ant-sb3/test/summary.json) passes the [preregistered competence check](../preregistration.md#data-and-separation). Holding the scored goal and starting state fixed, changing the requested destination markedly reduces the chance of arriving at the original one. This is a causal test of the **goal input** in one saved policy. Individual neurons, circuits, other policies and generalization to navigation through mazes are separate questions.

## Independent checks

- The [lock](../../results/ant-sb3/audit/lock.json) was replayed from the published archive before the first held-out trial. The [actor audit](../../scripts/audit_trips.py) recomputed first hits, relative target offsets, reward totals and trace digests from the original-policy [trajectories](../../results/ant-sb3/test/trips/).
- The [paired reconstruction](../../src/publication/competence.py) evaluated body and goal seeds, initial distances, control identities, cyclic permutation, terminal distances, censoring, all metric means and the paired bootstrap. A final-decision arrival differs from a timeout at the same horizon. The [step curves](../../docs/first-hits.svg) include both time-zero arrivals and unsuccessful trips.
- The [recorded miss](../../results/ant-sb3/test/trips/0070-actor.json) made considerable progress but stopped outside the threshold without registering an unhealthy step. It was retained. The [zero-action baseline](../summary.md#locked-goal-reaching-check) outscored the original on cumulative reward despite reaching far fewer destinations. Longer episodes can collect more survival reward under [Farama's reward definition](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py). The objective for this study is reaching a location. The return is descriptive only.

## Residual limitations

The control archive stores episode summaries. The full sequence check applies to the unmodified actor. For the other arms we checked the saved summaries and the [implementation](../../src/locomotion/rollouts.py), which keeps the initial destination as the scoring target even when Farama supplies a fresh observation. A cyclic permutation reuses goals. A paired bootstrap handles shared starts but cannot fully represent that dependence. Treat the interval as approximate and conditional on the policy and assignment. The initial goal distribution and one threshold do not establish competence at arbitrary distances. The result qualifies the policy for the hidden response tests. It cannot alone justify interpreting any neuron as steering.
