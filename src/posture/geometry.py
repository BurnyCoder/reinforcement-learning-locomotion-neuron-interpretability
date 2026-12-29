"""Exact kinematic measurements for the second GoalReachAnt intervention study.

The declared geometry is in the Gymnasium 0.29.1 asset, lines 20–66.
https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml
Index order follows the joints in the asset, independently of motor order.
"""

import numpy as np

from sustained.design import HOLD

DISTAL = ("left_ankle_geom", "right_ankle_geom", "third_ankle_geom", "fourth_ankle_geom")


def vertical(state):
    """Third row of the rotation matrix from scalar-first MuJoCo quaternions."""
    q = state[:, 3:7]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(state).all():
        raise ValueError("Invalid pose")
    w, x, y, z = (q / norm).T
    return 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)


def clearances(state, up):
    """Analytic forward kinematics of the four diagonal limbs, in world height.

    Hip joints turn about local z. Ankle axes alternate sign relative to
    the tangential axis, so the vertical contribution depends on sx * sy.
    The minimum surface of a capsule lies on one of its two spherical ends.
    """
    zx, zy, zz = (v[:, None] for v in up)
    sx = np.array([1, -1, -1, 1])
    sy = np.array([1, 1, -1, -1])
    hip, ankle = state[:, 7:15:2], state[:, 8:15:2]
    base = state[:, 2:3]
    upper = base + 0.2 * (sx * zx + sy * zy)
    c, s = np.cos(hip), np.sin(hip)
    radial = (sx * c - sy * s) * zx + (sx * s + sy * c) * zy
    hinge = upper + 0.2 * radial
    end = hinge + 0.4 * (radial * np.cos(ankle) - np.sqrt(2) * sx * sy * np.sin(ankle) * zz)
    # The torso sphere always extends below the proximal end at its own center.
    lower = np.minimum(np.minimum(upper, hinge), end).min(axis=1) - 0.08
    return end - 0.08, np.minimum(state[:, 2] - 0.25, lower)


def signals(state, axis):
    """Left position, four tips, negative height, two elevations, floor gap, hips and inversion."""
    zx, zy, zz = up = vertical(state)
    tips, minimum = clearances(state, up)
    left = state[:, 1] * axis[0] - state[:, 0] * axis[1]
    angles = np.degrees(np.arcsin(np.clip(np.column_stack([zx, zy]), -1, 1)))
    return np.column_stack(
        (left, tips, -state[:, 2], angles, minimum, np.degrees(state[:, 7:15:2]), zz < 0)
    )


def aggregates(v):
    """Extend an early endpoint only for analysis. Use sampled maxima for flight."""
    if not 1 <= len(v) <= HOLD:
        raise ValueError("Expected the post-action segment")
    out = (v.sum(axis=0) + (HOLD - len(v)) * v[-1]) / HOLD
    out[0] = v[-1, 0]
    out[8] = v[:, 8].max()
    return out


def describe(trip, axis):
    """Record all usable hold outcomes, including early stops, failures and support checks."""
    s = trip["state"]
    stop = min(len(s) - 1, HOLD)
    v = signals(s[1 : stop + 1], axis)
    motion = aggregates(v)
    motion[0] -= s[0, 1] * axis[0] - s[0, 0] * axis[1]
    return {
        "motion": motion,
        "stable": bool(trip["healthy"][:stop].all() and not v[:, -1].any()),
        "healthy": bool(trip["healthy"][:stop].all()),
        "steps": len(s) - 1,
        "arrival": trip["hit"],
        "rms": float(np.mean(trip["magnitude"][:stop] ** 2) ** 0.5),
        "outside": float(trip["outside"][:stop].mean()),
        "end": s[stop, :3],
    }


def inspect_geometry(model, state):
    """Independent pilot check using every named capsule after full forward dynamics.

    https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-forward
    """
    import mujoco as mj

    d = mj.MjData(model)
    distal = [model.geom(name).id for name in DISTAL]
    caps = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
    if len(caps) != 12:
        raise ValueError("Changed Ant geometry")
    expected = []
    for q in state:
        d.qpos[:] = q[:15]
        d.qvel[:] = q[15:]
        mj.mj_forward(model, d)
        z = d.geom_xpos[:, 2]
        tangent = d.geom_xmat[caps, 8]
        lower = (z[caps] - np.abs(tangent) * model.geom_size[caps, 1] - model.geom_size[caps, 0]).min()
        torso = d.body("torso")
        low = min(lower, torso.xpos[2] - model.geom("torso_geom").size[0])
        tips = 2 * z[distal] - d.xpos[model.geom_bodyid[distal], 2] - model.geom_size[distal, 0]
        expected.append([*torso.xmat[6:9], *tips, low])
    up = vertical(state)
    measured = np.column_stack((*up, *clearances(state, up)))
    np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-10)
    return float(np.max(np.abs(measured - expected)))
