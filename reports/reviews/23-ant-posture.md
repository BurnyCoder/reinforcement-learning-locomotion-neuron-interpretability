# Review of the new Ant posture design

The earlier screen showed the best opposite-direction option and variation in final height. Treat these observations as exploratory. The [new protocol](../ant-posture-protocol.md) commits to separate held-out starts for every formal contrast. Stable-looking edits and crashes are both interesting for a video, but their scientific meanings differ. The inversion hypothesis is specifically about destabilization. All other outcomes require the independent stability gate. The one-checkpoint intervals quantify reset variation under one goal distribution and do not estimate transfer across training seeds.

Raw height can vary with gait phase. Use interval means for posture and a separately registered peak for clearance. A peak in one sampled pose is weaker evidence for sustained change. Check each geometric transformation against the [original MuJoCo model](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml). A maximum four-foot height would confuse a single lifted leg with flight. Minimum height across every capsule and the torso is the relevant quantity for whole-body separation from the floor. Report signed paired changes and absolute values so that increased clearance cannot alone be described as a jump.

A doubled level is an artificial intervention. Highlight it directly on the video. Even a normal scalar can be implausible jointly. Matched random edits can leave the ReLU domain and matching peers by activation statistics does not equalize their outgoing weights. Compare both. Candidate reuse across the two studies would conflate the number of effects with the number of neurons. Explicitly prohibit reuse and display the cross-outcome table. Avoid interpreting selected extrema as functions uniquely implemented by one neuron.

## Checks before policy execution

The first implementation of the analytical ankle rotations failed the [test against MuJoCo](../../tests/test_posture.py). The third and fourth legs had the wrong vertical sign. The [XML ankle axes](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml#L27-L63) are proportional to (−sx sy, 1, 0) for leg diagonal (sx, sy, 0). The normalized axis crossed with that diagonal gives vertical component −√2 sx. After correcting that term, arbitrary poses and a symmetric bent-leg case agreed with the simulator. No new Ant trial had started. Keep an independent comparison for the actual trajectories.

The selection tests cover exclusion of prior units, refusal of unstable choices for ordinary outcomes, an explicit outside-range flag, refusal of an effect tied with the direction control, and the adverse-outcome exception. Full simulator trials still need to establish exact state restoration. Any camera overlay must follow the named joint ID in the [measurement code](../../src/posture/geometry.py).

## Pilot result

In the [new pilot](../../results/ant-posture/pilot/summary.json), all four identity interventions reproduced the original state sequence, commands and arrival in each archived reset. Geometry was verified on the original trajectories with a separate MuJoCo data object, without perturbing the solver state used by the policy. This permits the prespecified screen. It is not a test of steering efficacy.

## Before replication

The [independent screen reconstruction](../../results/ant-posture/audit/screen.json) recovered the choices, component signs and controls from the entire matrix. It checked the empirical quantile, bounds, weighted frequencies and root mean square distances before sorting the candidates separately. The [frozen list](../../results/ant-posture/freeze.json) includes a foot and a lean intervention at double the maximum. Label these artificial in all reports. The opposite lateral shift is a prior lead. It remained positive on average but included a stability failure. The selected hip change and lowered torso look large in the screen.

The whole-body clearance candidate looks weak. The inversion candidate produced very little inverted time. Ranking by mean minus standard deviation penalizes a rare fall and can select an almost null response. Keep both assigned tests, even if they fail, and do not infer a jump from increased foot clearance. Replication outcomes remain unopened.
