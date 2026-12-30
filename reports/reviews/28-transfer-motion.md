# How much did the body move after a swap?

The [transfer protocol](../transfer-protocol.md#paired-interventions) asks about movements as well as action changes. Earlier tables reported the donor projection, motor change, time and terminal outcomes. Several short-window measurements were available only in the [raw records](../../results/transfer/). This review adds them to the reporting for all transfer policies. I wrote the display after seeing the MountainCar and PointMass results, before the held-out Swimmer, Hopper or Walker replays. The [original analysis](../../src/transfer/outcomes.py) is unchanged. No new acceptance criterion applies.

## What to read in the tables

A donor supplied a hidden response from a different visit to the same episode. The command projection is positive when the edited command moves toward the donor’s command. The physical change compares the new body state with what would have happened from that very same recipient without the edit. Its sign refers to the displayed coordinate, so even a positive projection need not produce a positive physical change. Averaging the opposite directions within each reset can cancel effects.

The [independent calculation](../../src/publication/motion_readout.py) uses the stored state at the earlier of the window end or termination and checks that the saved endpoint agrees. Average horizontal speed divides by elapsed time, excluding any time after a stop. Each other measurement describes the endpoint. The [audit](../../src/publication/transfer_effect_audit.py) recomputes paired changes for every swap and every random direction. It verifies the per-reset matrices, means and the selected candidates’ paired intervals. The signed differences in the two columns use the same intact control. The intervals are pointwise. Comparing their overlap is not a test of the contrast between arms. No adjustment for selecting a particularly interesting coordinate is implied.

## Coordinate checks

- [MountainCar](https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L86-L117) uses one unit of time per decision. Road elevation follows the environment’s rendering function. It is determined by horizontal position, so it supplies no independent measurement of the motor.
- [PointMass](https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml) has a central target. The dot product of velocity and the outward radial unit vector measures motion away from it. The archived convention assigns zero at the exact center, where the direction is undefined. A tiny reduction in radius need not affect target membership.
- [Swimmer’s joint order](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/assets/swimmer.xml) and [input definition](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/swimmer_v3.py#L58-L66) locate the internal angles and their rates. Check the observed values against simulator coordinates after single-precision input conversion. The first joint minus the second describes their relative configuration. It cannot identify a phase shift in a periodic stroke.
- [Hopper’s vertical speed](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/hopper_v3.py#L76-L82) is clipped before the controller receives it. Check the displayed value against clipped velocity and use the actual [torso coordinates](https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/assets/hopper.xml) for height and tilt. A single endpoint cannot establish a full jump.
- [BipedalWalker](https://github.com/openai/gym/blob/v0.21.0/gym/envs/box2d/bipedal_walker.py#L401-L457) receives foot contact indicators. The [adapter](../../src/transfer/tasks.py) records the positions of the lower-leg bodies. Their offsets from the hull are only proxies for placement. Checking that a sensor is binary cannot independently reconstruct a contact from video or recover the contact manifold.

The [tests](../../tests/test_motion_readout.py) include a shortened trip, swapped signs, a joint reading inconsistent with the state, a speed beyond the sensor limit, invalid contact, a zero-radius target and missing controls.

## Earlier trajectories

The [ARS](../../results/transfer/car-ars/audit/edits.json) and [PPO](../../results/transfer/car-ppo/audit/edits.json) checks reproduced the stored measurements. The signed shift in horizontal position is small for every selected unit. The [sustained suppression test](../experiments/car-ars/experiment.md) changes the duration and type of intervention and measures time to the finish. Its delay cannot be attributed to an isolated swap.

The [PointMass verification](../../results/transfer/pointmass/audit/edits.json) recovered the signed motion and outward velocity changes. The [table](../experiments/pointmass/experiment.md) shows a small reduction in distance for both selected units. Occupancy was already at its ceiling over these suffixes. Neither observation establishes better target reaching.

## Swimmer

For both [discovery candidates](../../results/transfer/swimmer/edits/discovery/summary.json), a swap increased average horizontal speed in the short window and changed both relative joint measurements. The [full remaining trip](../experiments/swimmer/experiment.md) gives no clear gain for either swap. Sustained suppression or mean replacement of the earlier candidate shows a positive speed difference over the suffix. These interventions lasted longer and the unit was selected for its immediate command projection. They cannot establish that the controller should generally swim with this unit removed. The [independent state check](../../results/transfer/swimmer/audit/edits.json) recovered the measured angle and rate contrasts.

## Hopper

The [two discovery choices](../../results/transfer/hopper/edits/discovery/summary.json) changed the bounded command toward the donor’s command by more than either set of matched controls on the [reserved pairs](../../results/transfer/hopper/edits/test/summary.json). The original minus swap intervals for mean speed over the rest of the trip both span zero. The [measured short effects](../experiments/hopper/experiment.md) point in opposite directions for the two candidates. Height, tilt and observed vertical speed also change. The speed averages over the first few decisions are small relative to the speed of intact travel. These tests support a role in immediate command selection. Neither demonstrates a general way to make Hopper travel faster.

The [independent reconstruction](../../results/transfer/hopper/audit/edits.json) includes the command, physical outcomes and controls in both directions. Many random changes depart from the sampled coordinate range. The matched-neuron comparison limits dependence on this imperfect control. The [sampling audit](29-constant-responses.md) also cautions that values outside a sampled range can occur naturally.

The [held-zero and held-mean arms](../experiments/hopper/experiment.md) produced positive differences in mean horizontal speed over the remaining part of these matched trips for both candidates. These arms repeatedly overrode the response. The brief controls matched a single substitution. They do not address whether a sustained change to a different neuron could give a similar speed gain. A test of superior speed would need matched sustained controls and new starts.
