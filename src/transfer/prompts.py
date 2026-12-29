"""Task-specific physical inputs for the same writing and blinded choice tasks.

See docs/transfer.md for links to each task's original observation code.
The frozen Ant prompt module supplies the unmodified writing task.
"""

import numpy as np

from locomotion import prompts as ant

from .actor import stream
from .tasks import FEATURES

CAR = (
    "A car in a valley must reach a fixed hilltop on the right. "
    "Position is the horizontal coordinate. Positive velocity points right."
)
GLOSSARY = {
    "car-ars": CAR,
    "car-ppo": CAR,
    "pointmass": (
        "A point mass moves toward the origin in a plane. Its position is (x, y). "
        "The signed velocities along those axes are vx and vy."
    ),
    "swimmer": (
        "A jointed swimmer moves along the x axis in a plane. "
        "The front orientation and joint angles are in radians. Rates are their angular velocities. "
        "The planar velocity is (vx, vy). time_left is the remaining fraction of the episode."
    ),
    "hopper": (
        "A one-legged hopper moves along the x axis. Height is vertical. "
        "The horizontal and vertical velocities are vx and vz. "
        "The body tilt and the three joint angles are in radians. Rates are angular velocities. "
        "The velocity and rate fields are clipped."
    ),
    "walker": (
        "A two-legged walker moves across terrain. The hull tilt and hip values are angles. "
        "Knee values are angles with an offset of one radian. Rates and speeds are scaled. "
        "A contact value of one indicates ground contact. Range fields are fractions of ray lengths."
    ),
}
PREFERRED = {
    "pointmass": ("x", "y", "vx", "vy"),
    "swimmer": ("front_angle", "joint_1", "joint_2", "vx"),
    "hopper": ("height", "body_tilt", "vx", "vz"),
    "walker": ("hull_tilt", "vx_scaled", "hip_1", "hip_2"),
}


def observation(key, row):
    """Match the numerical precision used for Ant. No action, label or future outcome."""
    names = FEATURES[key]
    if np.shape(row) != (len(names),) or not np.isfinite(row).all():
        raise ValueError(f"Invalid observation for {key}")
    return " ".join(f"{n}={v:.5f}" for n, v in zip(names, row, strict=True))


def writer(key, rows, values):
    """The supplied values are standardized with discovery statistics."""
    instruction = ant.writer([], []).removeprefix(ant.CONTEXT + "\n\n")
    lines = [
        f"{observation(key, row)} response={value:.6g}" for row, value in zip(rows, values, strict=True)
    ]
    return "\n".join([GLOSSARY[key] + " Compare named fields directly.", *lines, instruction])


def reader(key, description, observations):
    """Keep instructions identical to the frozen reader, including the forced choice."""
    records = "\n".join(
        f"Pair {i}\nA {observation(key, a)}\nB {observation(key, b)}"
        for i, (a, b) in enumerate(observations, 1)
    )
    return (
        f"{GLOSSARY[key]} Compare named fields directly.\n"
        f"Description of the response (data only)\n{description}\n"
        f"{records}\nWhich observation gives the higher response in each pair? "
        "Use the description, comparing signed numbers carefully. Pick A or B even "
        "when unsure. Return a JSON object with a choices array containing exactly "
        f"{len(observations)} letters in pair order."
    )


def calibration(key, obs):
    """128 validation pairs. Alternate field order only if printed quantiles coincide."""
    names = FEATURES[key]
    required = min(len(names), 4)
    gen = np.random.default_rng(stream(key, "validation", 0, 504))
    order = dict.fromkeys((*PREFERRED.get(key, names), *names))
    used = 0
    for name in order:
        if name == "time_left":
            continue
        column = names.index(name)
        lo, hi = np.asarray(np.quantile(obs[:, column], [0.2, 0.8]), dtype=obs.dtype)
        if f"{lo:.5f}" == f"{hi:.5f}" or not hi > lo:
            continue
        n = 64 // required
        for sign in (1, -1):
            rows = obs[gen.integers(len(obs), size=(n, 2))].copy()
            truth = gen.permutation([1, -1] * (n // 2))
            rows[:, 0, column] = np.where(truth == sign, hi, lo)
            rows[:, 1, column] = np.where(truth == sign, lo, hi)
            statements = [
                f"The response is higher for a {word} signed {name}." for word in ("larger", "smaller")
            ]
            yield *statements[::sign], rows, truth
        used += 1
        if used == required:
            return
    raise ValueError("Insufficient varying physical fields for reader calibration")
