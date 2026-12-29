"""Display and independently check the early measurements in the transfer protocol.

Use archived body states, without invoking transfer.outcomes or the simulation.
The environment mappings and limitations are in reports/reviews/28-transfer-motion.md.
"""

import numpy as np

# These are the fields recorded at the end of the short replay window. Keeping
# their native units avoids turning a change in posture into a success measure.
LABELS = {
    "car": {"position": "Position", "velocity": "Velocity", "height": "Road height"},
    "pointmass": {"distance": "Target distance", "radial_speed": "Outward speed"},
    "swimmer": {"joint_difference": "Joint angle difference", "relative_rate": "Joint rate difference"},
    "hopper": {"height": "Height", "vertical_speed": "Observed vertical speed", "tilt": "Torso tilt"},
    "walker": {
        "contact_1": "Leg 1 contact",
        "contact_2": "Leg 2 contact",
        "leg_1_x": "Leg 1 offset",
        "leg_2_x": "Leg 2 offset",
    },
}

NOTES = {
    "car": "Time is in decisions. Road height follows the rendering equation at the car’s horizontal position.",
    "pointmass": "Positive radial speed means moving away from the target. At its exact center the radial term is set to zero.",
    "swimmer": "The two differences use the first internal joint minus the second, in radians and radians per second. A single time point cannot establish a change in stroke timing.",
    "hopper": "Torso tilt is in radians. The vertical speed comes from the clipped policy observation. This snapshot alone cannot distinguish takeoff from landing.",
    "walker": "Contact changes are differences in fractions. Offsets measure lower-leg body positions relative to the hull along x. They do not measure where the foot touched the ground. Matching uses the early gait only.",
}


def rows(key, effects, interval):
    """Use every measured field, with the original controller as the reference for both arms."""
    names = {"speed5": "Mean x speed", **LABELS[key.split("-")[0]]}
    return [
        [label, interval(effects["swap_" + field]), interval(effects["random_" + field])]
        for field, label in names.items()
    ]


def early_changes(key, r):
    """Reconstruct signed changes by direction and arm, retaining terminal positions."""
    path = r["trajectory"]
    # A short episode is padded by its last observation. Index the true stop
    # directly and check the padding, so a false stationary tail cannot pass.
    length = np.minimum(r["steps"], path.shape[2] - 1)
    if np.any(length <= 0) or not np.isfinite(r["dt"]) or r["dt"] <= 0:
        raise ValueError("Invalid elapsed motion time")
    a, b = np.indices(length.shape)
    end = path[a, b, length]
    np.testing.assert_array_equal(end, path[:, :, -1])
    obs = r["early"][a, b, length - 1]
    np.testing.assert_array_equal(obs, r["early"][:, :, -1])
    x = end[..., 0]
    out = {"speed5": (x - path[:, :, 0, 0]) / (length * r["dt"])}
    if key.startswith("car-"):
        # https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L116-L117
        out.update(position=x, velocity=end[..., 1], height=0.55 + 0.45 * np.sin(3 * x))
    elif key == "pointmass":
        # The target in dm_control 1.0.14 sits at the origin. Project velocity
        # on the radial unit vector, leaving the prespecified zero at the origin.
        radius = np.hypot(x, end[..., 1])
        dot = x * end[..., 2] + end[..., 1] * end[..., 3]
        out.update(
            distance=radius,
            radial_speed=np.divide(dot, radius, out=np.zeros_like(dot), where=radius > 0),
        )
    elif key == "swimmer":
        # Gym omits the two sliders. The policy sees float32 joint readings.
        readings = end[..., [3, 4, 8, 9]].astype(np.float32).astype(float)
        np.testing.assert_allclose(obs[..., [1, 2, 6, 7]], readings, atol=1e-7)
        out.update(joint_difference=obs[..., 1] - obs[..., 2], relative_rate=obs[..., 6] - obs[..., 7])
    elif key == "hopper":
        # Gym clips the second velocity, even if a large speed triggers termination.
        out.update(height=end[..., 1], vertical_speed=np.clip(end[..., 7], -10, 10), tilt=end[..., 2])
        for i, k in ((0, "height"), (6, "vertical_speed"), (1, "tilt")):
            np.testing.assert_allclose(obs[..., i], out[k], atol=1e-8)
    elif key == "walker":
        # Contacts are sensed by Box2D and cannot be inferred from body position.
        np.testing.assert_equal(np.isin(obs[..., [8, 13]], [0, 1]).all(), True)
        out.update(
            contact_1=obs[..., 8],
            contact_2=obs[..., 13],
            leg_1_x=end[..., 4] - x,
            leg_2_x=end[..., 6] - x,
        )
    else:
        raise ValueError(key)
    (base,) = np.flatnonzero(r["arm"] == "original")
    return {k: v - v[:, [base]] for k, v in out.items()}


def measurements(key, r, widths):
    """Average directions equally and aggregate the repeated controls within a start."""
    delta = early_changes(key, r)
    ids = np.cumsum([0, *widths[:-1]])[r["layer"]] + r["unit"]
    result = {}
    for arm in ("swap", "random"):
        select = r["arm"] == arm
        group = ids[select]
        counts = np.bincount(group, minlength=sum(widths))
        if len(counts) != sum(widths) or not np.all(counts):
            raise ValueError("Missing or unexpected unit")
        for name, change in delta.items():
            total = np.zeros(len(counts))
            np.add.at(total, group, change[:, select].mean(axis=0))
            result[arm + "_" + name] = total / counts
    return result
