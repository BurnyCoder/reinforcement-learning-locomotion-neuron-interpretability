"""Check both new replay observations against MuJoCo and the original trajectory math.

Run after run.py report. This reads the published browser payload, never the
release exporter. No commands are generated or applied to a robot.
"""

import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.ant import Ant
from sustained.design import HOLD, WARM, outcome


def physical(env, name, states, axis, t):
    """Use the declared goal axis and the current asset's shape and body frames."""
    if name in ("left", "sideways", "delay", "rotation"):
        side, turn, loss, _ = outcome(states[: t + 1], axis)
        return {"left": side, "sideways": side, "delay": -loss, "rotation": turn}[name]
    # Forward dynamics computes the world geometry without integrating a step.
    # https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-forward
    m, d = env.model, env.data
    d.qpos[:], d.qvel[:] = states[t, :15], states[t, 15:]
    mj.mj_forward(m, d)
    body = d.body("torso")
    if name == "crouch":
        return body.xpos[2]
    if name == "inversion":
        return float(body.xmat[8] < 0)
    if name == "hip":
        return np.degrees(d.joint("hip_1").qpos[0])
    if name == "lean":
        return np.degrees(np.arcsin(body.xmat[6]))
    if name == "foot":
        # The foot tip is the capsule end opposite the ankle joint, minus its radius.
        g = m.geom("left_ankle_geom").id
        return 2 * d.geom_xpos[g, 2] - d.xpos[m.geom_bodyid[g], 2] - m.geom_size[g, 0]
    if name != "spring":
        raise ValueError(name)
    caps = m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE
    lowest = (
        d.geom_xpos[caps, 2] - abs(d.geom_xmat[caps, 8]) * m.geom_size[caps, 1] - m.geom_size[caps, 0]
    )
    return min(lowest.min(), body.xpos[2] - m.geom("torso_geom").size[0])


def verify(index, env):
    """Trace each cell to its source, including empty cells at early goal hits."""
    assert index["release"] == WARM + HOLD
    assert np.isclose((index["after"] - index["release"]) * env.dt, 0.25)
    assert np.isclose(index["dt"], env.dt)
    cells, stopped, maximum, trials = 0, [], 0.0, 0
    for clip in index["clips"]:
        slot = clip["slot"]
        name = clip["name"].removeprefix("ant-")
        for phase in ("replicate", "bearings"):
            folder = Path("results") / clip["study"] / phase
            report = json.loads((folder / "summary.json").read_bytes())
            assert report["outcomes"][slot]["candidate"]["name"] == name
            batch = clip["snapshots"][phase]
            assert len(batch) == report["n"]
            arms = ["original", f"full{slot}"]
            if phase == "replicate":
                arms.insert(1, f"random{slot}")
            for i, series in enumerate(batch):
                file = folder / f"{i:03}.npz"
                assert hashlib.sha256(file.read_bytes()).hexdigest() == report["hashes"][file.name]
                trials += 1
                with np.load(file, allow_pickle=False) as raw:
                    for arm, pair in zip(arms, series, strict=True):
                        q = raw[arm + "_state"]
                        for t, value in zip([HOLD, HOLD + 5], pair, strict=True):
                            if t >= len(q):
                                assert value is None and raw[arm + "_hit"]
                                assert np.linalg.norm(q[-1, :2] - raw["goal"]) < index["threshold"]
                                stopped.append([name, phase, i, arm, WARM + len(q) - 1, WARM + t])
                                continue
                            reference = physical(env, name, q, raw["axis"], t)
                            error = abs(float(reference) - value)
                            assert error < 1e-10, (name, phase, i, arm, t, error)
                            maximum = max(maximum, error)
                            cells += 1
    return {"comparisons": trials, "observed": cells, "max_abs_error": maximum, "absent": stopped}


if __name__ == "__main__":
    source = Path("docs/poses/index.json").read_bytes()
    with closing(Ant()) as ant:
        result = verify(json.loads(source), ant.env)
    result["index_sha256"] = hashlib.sha256(source).hexdigest()
    output = Path("results/film-release/audit.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))
