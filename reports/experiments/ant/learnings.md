# GoalReachAnt design notes

[Farama's wrapper](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L93-L118) updates the target before returning the next observation. Comparing only the returned goal to the current position could mark arrivals as misses. The adapter holds the original target through the externally scored first hit. The training threshold overrides the wrapper default.

The two target coordinates are observed directly. Their predictability alone cannot identify steering. The paired intervention and random controls test that separate claim.

In the [engineering results](../../../results/ant/pilot/summary.json), doing nothing accumulated more average reward than the actor. Trials end on arrival, while the simulator pays survival reward every step. The prespecified success criterion uses first arrival, and a starting point inside the goal counts in every condition. The [paired replay check](../../../results/ant/steering/pilot/summary.json) also produced negative mean early shifts for the whole layer and whole goal. The tiny engineering sample cannot tell whether short-term motion reliably follows the changed command. Keep the prespecified horizon and test sensitivity on fresh starts.
