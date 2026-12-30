"""Export small, view-independent 3D replays from the archived Ant poses.

No policy call, integration, or control fitting occurs here. The renderer draws
the capsule endpoints and torso direction after restoring each saved pose.
Positions are for display. Scores and hits come from the original records.
"""

import base64
import hashlib
import json
from contextlib import closing

import mujoco as mj
import numpy as np

from locomotion.ant import GOAL_THRESHOLD, Ant
from locomotion.freeze import fingerprint
from locomotion.runtime import log
from sustained.design import FREE, HOLD, WARM

from .clip_notes import seconds
from .film_release import AFTER
from .holds import unit
from .release_notes import LABELS
from .steering_gallery import ordered

SCALE = 1000
STUDIES = {"films": "ant-hold", "posture": "ant-posture"}
PHASES = ("replicate", "bearings")


def geometry(env, q):
    """Recover the center, twelve capsule ends and two torso arrow points at each time."""
    if not np.isfinite(q).all() or np.any(np.linalg.norm(q[:, 3:7], axis=1) == 0):
        raise ValueError("Invalid pose in Ant trace")
    # https://mujoco.readthedocs.io/en/2.3.7/XMLreference.html#body-geom
    # In the Ant XML, the negative local Z end of each capsule is distal.
    model, d = env.model, env.data
    if model.ngeom != 14 or not np.all(model.geom_type[2:] == mj.mjtGeom.mjGEOM_CAPSULE):
        raise ValueError("Different Ant geometry")
    lengths = model.geom_size[2:, 1:2]
    result = np.empty((len(q), 15, 3))
    for points, state in zip(result, q, strict=True):
        d.qpos[:] = state[:15]
        # https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-fwdposition
        mj.mj_fwdPosition(model, d)
        points[0] = d.geom_xpos[1]
        points[1:13] = d.geom_xpos[2:] - lengths * d.geom_xmat[2:, 2::3]
        # Same body axis and local offsets as publication.hold_scene.arrow.
        r = d.geom_xmat[1].reshape(3, 3)
        origin = points[0] + 0.29 * r[:, 2]
        points[13] = origin - 0.12 * r[:, 0]
        points[14] = origin + 0.49 * r[:, 0]
    return result


def encode(points):
    """Round once for display. Reject overflow instead of wrapping a long trajectory."""
    rounded = np.rint(points * SCALE)
    limits = np.iinfo(np.int16)
    if not np.isfinite(rounded).all() or rounded.min() < limits.min or rounded.max() > limits.max:
        raise ValueError("Pose exceeds the signed display range")
    return base64.b64encode(rounded.astype("<i2").tobytes()).decode("ascii")


def trial(env, raw, phase):
    """Preserve the warmup and the first hit. A broad-direction trial has no random arm."""
    output = {"goal": raw["goal"].tolist(), "axis": raw["axis"].tolist(), "arms": {}}
    warm = raw["warm"]
    branches = [name.removesuffix("_state") for name in raw.files if name.endswith("_state")]
    if len(warm) != WARM + 1 or any(k.startswith("random") for k in branches) != (phase == "replicate"):
        raise ValueError("Unexpected Ant branch or warmup")
    for arm in branches:
        branch = raw[arm + "_state"]
        if not np.array_equal(warm[-1, :15], branch[0, :15]):
            raise ValueError("Different starting pose")
        q = np.vstack((warm[:-1, :15], branch[:, :15]))
        near = np.flatnonzero(np.linalg.norm(q[:, :2] - raw["goal"], axis=1) <= GOAL_THRESHOLD)
        hit = bool(raw[arm + "_hit"])
        end = len(q) - 1
        if near.tolist() != ([end] if hit else []) or (not hit and end != WARM + HOLD + FREE):
            raise ValueError("Invalid first arrival or shortened timeout")
        output["arms"][arm] = {"end": end, "hit": hit, "points": encode(geometry(env, q))}
    return output


def measurements(raw, rows, phase):
    """Read the exact per-panel measurements in the film's units and left-to-right order."""
    names = raw["names"].tolist()
    values = raw["motion"] if "motion" in raw else raw["pose"]
    result = {}
    for row in rows:
        j = row["slot"]
        labels = ["original", f"{j}_full"]
        if phase == "replicate":
            labels.insert(1, f"{j}_random0")
        c = row["candidate"]
        v = values[[names.index(k) for k in labels], c.get("feature", j)]
        change = float(c["sign"] * (v[-1] - v[0]))
        if c["name"] in ("crouch", "delay"):
            v = -v
        result[row["clip"]["name"]] = {"values": v.tolist(), "change": change}
    return result


def save(path, record):
    """Publish a complete file in one replacement so a local viewer cannot read a partial pose."""
    raw = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if not path.exists() or path.read_bytes() != raw:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def make_index(rows, env):
    """Expose the same selected units, warmup and time scale as the recorded MP4s."""
    (dt,) = {seconds(row["clip"]) for row in rows}
    return {
        "scale": SCALE,
        "dt": dt,
        "warm": WARM,
        "release": WARM + HOLD,
        "after": AFTER,
        "limit": WARM + HOLD + FREE,
        "torso": float(env.model.geom_size[1, 0]),
        "limb": float(env.model.geom_size[2, 0]),
        "threshold": GOAL_THRESHOLD,
        "clips": [
            {
                "name": r["clip"]["name"],
                "title": r["title"],
                "neuron": unit(r["candidate"]),
                "level": r["level"],
                "passed": r["passed"],
                "artificial": r["extrapolated"],
                "study": STUDIES[r["source"]],
                "section": r["source"],
                "slot": r["slot"],
                "start": r["clip"]["start"],
                "coordinate": LABELS[r["name"]],
                "snapshots": {p: r["clip"]["release"][p] for p in PHASES},
                "replicate": [],
                "bearings": [],
            }
            for r in rows
        ],
        "files": {},
    }


def export(base, holds, posture):
    """Validate all scores against the registered summaries before writing the browser index."""
    folder = base / "docs/poses"
    folder.mkdir(exist_ok=True, parents=True)
    rows = ordered(holds, posture)
    with closing(Ant()) as ant:
        index = make_index(rows, ant.env)
        for source, study in STUDIES.items():
            original = holds if source == "films" else posture
            picks = [r for r in rows if r["source"] == source]
            entries = [c for c in index["clips"] if c["study"] == study]
            for phase in PHASES:
                count = original[phase]["n"]
                log(f"Restoring {count} saved {study} {phase} trials")
                for i in range(count):
                    path = base / "results" / study / phase / f"{i:03}.npz"
                    key = f"{study}-{phase}-{i:03}.json"
                    with np.load(path, allow_pickle=False) as raw:
                        record = trial(ant.env, raw, phase)
                        record["measure"] = measurements(raw, picks, phase)
                    record.update(study=study, phase=phase, start=i, source=fingerprint(path))
                    index["files"][key] = save(folder / key, record)
                    for clip in entries:
                        clip[phase].append(record["measure"][clip["name"]]["change"])
    for clip, row in zip(index["clips"], rows, strict=True):
        for phase, bounds in (("replicate", "narrow"), ("bearings", "broad")):
            np.testing.assert_allclose(np.mean(clip[phase]), row[bounds]["mean"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            clip["replicate"][clip["start"]], row["clip"]["effect"], atol=1e-10, rtol=0
        )
    save(folder / "index.json", index)
    return index
