"""Geometry and clock for synchronized, fixed-scale Ant replays."""

import numpy as np
from scipy.spatial.transform import Rotation

from sustained.design import HOLD, WARM


def point_map(paths, goal, axis, box):
    """Fit the entire recording once. World left is up and goalward travel is right."""
    x0, y0, x1, y1 = box
    project = np.array([axis, [axis[1], -axis[0]]]).T
    xy = np.vstack([*paths, goal]) @ project
    size = np.ptp(xy, axis=0)
    scale = np.min(np.array([x1 - x0, y1 - y0]) / np.maximum(size, 1e-9))
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    screen = np.array([x0 + x1, y0 + y1]) / 2
    return [(path @ project - center) * scale + screen for path in paths], scale


def series(q, axis):
    """Independently recover the signed motion history using scalar-last SciPy quaternions."""
    delta = q[:, :2] - q[WARM, :2]
    direction = Rotation.from_quat(q[:, [4, 5, 6, 3]]).apply([1, 0, 0])
    yaw = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    return np.column_stack([delta @ [-axis[1], axis[0]], np.degrees(yaw - yaw[WARM]), -delta @ axis])


def status(i):
    """A frame precedes its numbered command. At WARM + HOLD all edits have ended."""
    if i < WARM:
        return "Before"
    return "Hold" if i < WARM + HOLD else "Release"


def times(n):
    """Repeat each physical pose twice at the nominal frame rate for half-speed playback."""
    return np.repeat(np.arange(n), 2)
