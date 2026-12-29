# Review before transfer experiments

[Protocol](../transfer-protocol.md) · [source inventory](../controller-sources.md) · [Ant preregistration](../preregistration.md)

## Where a positive result could mislead us

- **An easier actuator test.** Moving a motor signal toward a donor command is mechanically easier than demonstrating destination-specific steering. A linear output can make a contribution large by construction. Report the physical endpoint and later recovery even if the command projection is favorable. Avoid a combined cross-task effect.
- **Conditioning on a successful movement.** Requiring a return visit or an opposite velocity preferentially admits particular trajectories. Report matching support, distance and any restrictions in time. Keep unmatched starts in the coverage denominator. The natural policy evaluation includes unpaired trials.
- **Inputs versus internal state.** An input perturbation as in [Jiang et al.](https://arxiv.org/pdf/2502.00684) can change the entire vector of responses. A scalar transfer changes just one recorded value at the chosen layer. Even an observed donor value can make the joint activation implausible. Compare matched peers and random directions and flag edits outside observed ranges.
- **Policy versus software.** PPO uses clipping here. ARS and DDPG squash their continuous action. Input scaling and Swimmer’s time field occur before the actor. A believable video cannot establish the archived action calculation. Compare the qualified [SB3 algorithms](../controller-sources.md) on identical inputs and preserve diagnostics. Pin simulator versions. The [PointMass source card](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0) does not identify a unique wrapper implementation. A direct [Control Suite](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/point_mass.py) replay would be a compatibility experiment. Likewise, a change from the original Gym MuJoCo bindings must be disclosed.
- **Language contamination.** A synthetic validation task tests simple rules, never the truth of a particular Qwen statement. The Ant diagnostic shows that array length can matter. Keep the primary batch format, display each calibration failure and score everything that was frozen. Do not rank policies by the output of an uncalibrated reader.
- **Task and policy confounding.** Each policy, even for the same hill, has its own optimization history. A paired test within one policy does not supply independent training seeds. Rotations measure basis variability. Mark transfer estimates as descriptive. Keep the circuit split reserved, including for any revision of candidate selection.

## How to falsify the intended reading

An unchanged response under donor transfer, a change matched by random controls, a poor prediction on unseen resets, or a successful command edit followed by rapid correction all weaken different claims. An equality or replay failure invalidates attribution rather than producing a biological or mechanical finding. Record those conditions before interpreting task progress.
