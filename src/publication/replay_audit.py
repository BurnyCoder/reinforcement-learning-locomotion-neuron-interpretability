"""Audit every released Ant pose against the joint angles without calling MuJoCo.

The axes and segment lengths come from the versioned Ant XML. This is a second
calculation, independent of the simulator's world-space geometry transforms.
https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml
"""

import base64
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from locomotion.freeze import fingerprint
from locomotion.runtime import log, read
from posture.geometry import aggregates, signals
from sustained.design import COUNTS, FREE, HOLD, WARM

from .hold_movie import series


def analytic(q):
    """Build limb segments about the local hip and ankle axes and rotate into world space."""
    sx = np.array([1, -1, -1, 1])
    sy = np.array([1, 1, -1, -1])
    h = q[:, 7:15:2]
    k = q[:, 8:15:2]
    # The proximal and middle segments span 0.2 per horizontal component before rotation.
    local = np.zeros((len(q), 15, 3))
    local[:, 1:13:3, :2] = 0.2 * np.column_stack((sx, sy))
    xy = np.stack((sx * np.cos(h) - sy * np.sin(h), sy * np.cos(h) + sx * np.sin(h)), axis=2)
    local[:, 2:13:3, :2] = local[:, 1:13:3, :2] + 0.2 * xy
    local[:, 3:13:3, :2] = local[:, 2:13:3, :2] + 0.4 * xy * np.cos(k)[:, :, None]
    local[:, 3:13:3, 2] = -0.4 * np.sqrt(2) * sx * np.sin(k)
    local[:, 13:] = [[-0.12, 0, 0.29], [0.49, 0, 0.29]]
    # SciPy uses scalar-last quaternions. MuJoCo stores w,x,y,z.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html
    rot = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()
    return np.einsum("ntj,nij->nti", local, rot) + q[:, None, :3]


def verify_arm(arm, q, goal, scale):
    """A hit ends a trace at its first qualifying decision. A miss runs to the cap."""
    hit = np.flatnonzero(np.linalg.norm(q[:, :2] - goal, axis=1) <= 0.2)
    expected = int(hit[0]) if hit.size else WARM + HOLD + FREE
    if arm["end"] != expected or expected != len(q) - 1 or arm["hit"] != bool(hit.size):
        raise ValueError("Wrong first hit or endpoint")
    points = np.frombuffer(base64.b64decode(arm["points"], validate=True), dtype="<i2")
    if points.size != len(q) * 45:
        raise ValueError("Incomplete pose series")
    error = float(np.max(np.abs(points.reshape(-1, 15, 3) / scale - analytic(q))))
    if not error <= 0.5 / scale + 1e-10:
        raise ValueError(f"Geometry error {error}")
    return error


def observed(c, q, axis):
    """Reconstruct the physical score from the full-precision poses underlying the movie."""
    key = c["name"]
    stop = WARM + HOLD
    if key in ("ant-sideways", "ant-rotation", "ant-delay"):
        values = series(q, axis)[min(stop, len(q) - 1)]
        return (
            values[0] if key == "ant-sideways" else values[1] if key == "ant-rotation" else -values[2]
        )
    seq = q[WARM + 1 : stop + 1].copy()
    seq[:, :2] -= q[WARM, :2]
    physical = aggregates(signals(seq, axis))
    feature = {
        "ant-left": 0,
        "ant-foot": 1,
        "ant-crouch": 5,
        "ant-lean": 6,
        "ant-spring": 8,
        "ant-hip": 9,
        "ant-inversion": 13,
    }
    return physical[feature[key]] * (-1 if key == "ant-crouch" else 1)


def audit(base):
    """Check all records, and count distinct stored paths separately from reusable comparisons."""
    folder = base / "docs/poses"
    index = read(folder / "index.json")
    result = {
        "files": 0,
        "comparisons": 0,
        "branches": 0,
        "poses": 0,
        "max_coordinate_error": 0.0,
        "max_measurement_error": 0.0,
    }
    for study in ("ant-posture", "ant-hold"):
        clips = [c for c in index["clips"] if c["study"] == study]
        for phase in ("replicate", "bearings"):
            for i in range(COUNTS[phase]):
                raw = base / "results" / study / phase / f"{i:03}.npz"
                name = f"{study}-{phase}-{i:03}.json"
                path = folder / name
                if fingerprint(path) != index["files"][name]:
                    raise ValueError("Mismatched display file")
                record = read(path)
                if (record["study"], record["phase"], record["start"], record["source"]) != (
                    study,
                    phase,
                    i,
                    fingerprint(raw),
                ):
                    raise ValueError("Mismatched source record")
                result["files"] += 1
                paths = {}
                with np.load(raw) as z:
                    np.testing.assert_array_equal(z["axis"], record["axis"])
                    np.testing.assert_array_equal(z["goal"], record["goal"])
                    for name, arm in record["arms"].items():
                        q = paths[name] = np.vstack((z["warm"][:-1, :15], z[name + "_state"][:, :15]))
                        diff = verify_arm(arm, q, record["goal"], index["scale"])
                        result["max_coordinate_error"] = max(diff, result["max_coordinate_error"])
                        result["branches"] += 1
                        result["poses"] += len(q)
                for c in clips:
                    j = c["slot"]
                    labels = ["original", f"full{j}"]
                    if phase == "replicate":
                        labels.insert(1, f"random{j}")
                    v = np.array([observed(c, paths[k], record["axis"]) for k in labels])
                    saved = record["measure"][c["name"]]
                    sign = (
                        -1 if c["name"] in ("ant-crouch", "ant-hip", "ant-sideways", "ant-delay") else 1
                    )
                    change = sign * (v[-1] - v[0])
                    delta = max(
                        float(np.max(abs(v - saved["values"]))), abs(float(change) - saved["change"])
                    )
                    if not delta < 1e-9 or c[phase][i] != saved["change"]:
                        raise ValueError(
                            f"Measurement discrepancy for {path.name} {c['name']}: {delta}"
                        )
                    result["max_measurement_error"] = max(delta, result["max_measurement_error"])
                    result["comparisons"] += 1
            log(f"Verified {study} {phase} replay poses and measurements")
    if len(index["files"]) != result["files"]:
        raise ValueError("Unexpected extra trials")
    return dict(result, index_sha256=fingerprint(folder / "index.json"), verified=True)


if __name__ == "__main__":
    from .replay import save

    report = audit(Path.cwd())
    dest = Path("results/ant-replay/audit.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    save(dest, report)
    log(report)
