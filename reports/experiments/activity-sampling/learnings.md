# What a constant in the fitted inventory means

[Ant](../../../results/activity-sampling/ant-sb3.json) sometimes produces a response between two sampled states. The [first recorded validation example for L3 U166](../../../results/ant-sb3/validation/trips/0003-actor.json) is a long unsuccessful trip. A high count on a few long trips can dominate totals over frames. See the [underlying trace](../../../results/ant-sb3/validation/trips/0003.npz). This observation is descriptive and cannot identify why the trip failed.

In [PointMass](../../../results/activity-sampling/pointmass.json), the same check found no departures from the sampled constant values. This supports a narrower claim about the observed inputs. It does not show that those units would be irrelevant for perturbed states or other targets.

Keep [the sampled comparison](../../preregistration.md#h1--primary-test-of-individual-neurons) unchanged. The full recordings let us check a limitation without redefining the fitted rules after seeing the test.
