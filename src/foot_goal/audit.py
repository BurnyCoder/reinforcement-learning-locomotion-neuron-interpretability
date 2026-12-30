"""Check recorded matches, applied dose and tip height independently of the trial loop."""

import numpy as np

from locomotion.ant import GOAL_THRESHOLD
from posture.geometry import DISTAL
from sustained.design import HOLD

from .design import AXES, arms, vectors


def check_doses(dose, magnitude, steps):
    """Check all edited norms including truncated random trajectories."""
    issued = np.arange(HOLD) < steps[..., None]
    np.testing.assert_array_equal(dose[~issued], 0)
    np.testing.assert_array_equal(dose[:, :, :2], 0)
    np.testing.assert_allclose(magnitude, abs(dose), atol=5e-6, rtol=3e-6)
    expected = np.where(issued[:, :, 12:], dose[:, :, 2:3], 0)
    np.testing.assert_array_equal(dose[:, :, 12:], expected)


def check_matched(f, index, c, stats):
    """Reject missing arms, altered contexts, a false sham or the wrong clamp level."""
    np.testing.assert_array_equal(f["names"], arms())
    np.testing.assert_array_equal(f["vectors"], vectors(index))
    path = f["warm_state"]
    np.testing.assert_array_equal(path[0, 0], path[1, 0])
    np.testing.assert_allclose(f["warm_goal"], path[:, 0, :2] + 9 * AXES, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(f["goal"], path[:, None, -1, :2] + 9 * AXES)
    for j in range(2):
        np.testing.assert_array_equal(f["obs"][:, j, :-2], path[:, -1, 2:])
        np.testing.assert_allclose(f["obs"][j, :, -2:], 9 * AXES, atol=2e-14, rtol=0)
    for key in ("commands", "qpos", "steps", "stable", "health", "motion", "arrival"):
        np.testing.assert_array_equal(f[key][:, :, 0], f[key][:, :, 1])
    steps = f["steps"]
    if not ((steps >= 1) & (steps <= HOLD)).all():
        raise ValueError("Invalid length")
    check_doses(f["dose"], f["magnitude"], steps)
    issued = np.arange(HOLD) < steps[..., None]
    levels = np.r_[c["value"], stats["level"][c["index"], 2], stats["level"][c["peers"], 3]]
    applied = f["original"][:, :, 2:12] + f["dose"][:, :, 2:12]
    np.testing.assert_array_equal(applied, np.where(issued[:, :, 2:12], levels[:, None], 0))
    np.testing.assert_array_equal(f["commands"][~issued], 0)
    q = f["qpos"]
    hits = np.linalg.norm(q[..., :2] - f["goal"][:, :, None, None, :], axis=-1) <= GOAL_THRESHOLD
    np.testing.assert_array_equal(hits.any(axis=-1), f["arrival"])
    np.testing.assert_array_equal(np.where(f["arrival"], hits.argmax(axis=-1) + 1, HOLD), steps)
    np.testing.assert_array_equal(f["healthy"], (f["health"] | ~issued).all(axis=-1))
    np.testing.assert_array_equal(f["stable"], f["healthy"] & (f["motion"][..., -1] == 0))
    for row, n in zip(q.reshape(-1, HOLD, 15), steps.ravel(), strict=True):
        if n < HOLD:
            np.testing.assert_array_equal(row[n:], np.broadcast_to(row[n - 1], row[n:].shape))


def check_tip(f, model, data):
    """MuJoCo places a capsule center halfway from the ankle hinge to the distal tip.

    The distal end is twice that center minus the ankle location. Strip its radius
    to obtain the height of the bottom of the end cap. See the pinned Ant XML
    https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml .
    """
    import mujoco

    geom = model.geom(DISTAL[0]).id
    body = model.geom_bodyid[geom]
    radius = model.geom_size[geom, 0]
    q = f["qpos"]
    heights = np.empty(q.shape[:-1])
    for i, pose in enumerate(q.reshape(-1, 15)):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        heights.flat[i] = 2 * data.geom_xpos[geom, 2] - data.xpos[body, 2] - radius
    observed = heights.mean(axis=-1)
    target = f["motion"][..., 1]
    np.testing.assert_allclose(observed, target, atol=1e-10, rtol=0)
    return float(np.max(np.abs(observed - target)))
