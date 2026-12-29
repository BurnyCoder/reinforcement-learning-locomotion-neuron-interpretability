# GoalReachAnt design notes

[Farama's wrapper](https://github.com/Farama-Foundation/Minari-Dataset-Generation-Scripts/blob/a8b7c7736451d422c46843876dccc0e078ec922b/scripts/D4RL/antmaze/reach_goal_ant.py#L93-L118) updates the target before returning the next observation. Comparing only the returned goal to the current position could mark arrivals as misses. The adapter holds the original target through the externally scored first hit. The training threshold overrides the wrapper default.

The two target coordinates are observed directly. Their predictability alone cannot identify steering. The paired intervention and random controls test that separate claim.
