# What the PointMass holds test

The [archived controller](https://huggingface.co/qgallouedec/ddpg-PointMassDMC-v0/tree/6e0c4d931208fa66bff14ae1a24aaab30092df7e) can converge to nearly the same position on many starts. This creates a useful controlled setting to ask whether two held outputs drive different movements from the same state. It limits generalization to diverse initial motions.

The [pilot audit](../../../results/point-hold/audit/pilot.json) compares full state and motor sequences in the original and restored simulations. The [screen audit](../../../results/point-hold/audit/screen.json) reconstructs the choices and controls from the full set of release vectors. The selected maxima can affect the robot even when the response recorded during training-like behavior rarely attains that value near the target. All interpretation is conditional on the [registered timing and comparisons](../../point-hold-protocol.md).

The [held-out comparison](experiment.md) distinguishes a particular direction from disturbing a successful agent. Most controls also moved the mass away. Predicting where the mass moved, conditional on which neuron changed, was more informative than predicting whether it would leave the target. All primary and control trajectories count. A near-stationary starting condition makes the direction reproducible but leaves performance earlier in a trip unknown.
