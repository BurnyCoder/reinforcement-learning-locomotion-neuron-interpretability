"""Check the replay against independent measurements, including a miss and a new bearing."""

import base64
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from locomotion.ant import Ant
from posture.geometry import clearances, vertical
from publication.replay import SCALE, encode, geometry, trial
from sustained.design import WARM


@pytest.mark.parametrize(
    "study,phase,start",
    [
        ("ant-hold", "replicate", 71),
        ("ant-posture", "replicate", 0),
        ("ant-hold", "bearings", 25),
        ("ant-posture", "bearings", 48),
    ],
)
def test_every_joint_and_arrival(study, phase, start):
    """The recorded contacts can end early. Test unpadded paths and the fixed clock."""
    path = Path("results") / study / phase / f"{start:03d}.npz"
    with closing(Ant()) as ant, np.load(path) as raw:
        record = trial(ant.env, raw, phase)
        names = [s.removesuffix("_state") for s in raw.files if s.endswith("_state")]
        assert sorted(record["arms"]) == sorted(names)
        assert any(p.startswith("random") for p in names) == (phase == "replicate")
        np.testing.assert_array_equal(record["goal"], raw["goal"])
        for arm in names:
            q = np.vstack((raw["warm"][:-1, :15], raw[arm + "_state"][:, :15]))
            data = record["arms"][arm]
            assert data["end"] == len(q) - 1
            near = np.flatnonzero(np.linalg.norm(q[:, :2] - raw["goal"], axis=1) < 0.20)
            assert data["hit"] == bool(len(near))
            if len(near):
                assert near.tolist() == [len(q) - 1]
            arr = (
                np.frombuffer(base64.b64decode(data["points"], validate=True), dtype="<i2").reshape(
                    -1, 15, 3
                )
                / SCALE
            )
            tol = 0.500001 / SCALE
            np.testing.assert_allclose(arr[:, 0], q[:, :3], atol=tol, rtol=0)
            leg = arr[:, 1:13].reshape(-1, 4, 3, 3)
            tips, bottom = clearances(q, vertical(q))
            np.testing.assert_allclose(leg[:, :, 2, 2] - 0.08, tips, atol=tol, rtol=0)
            low = np.minimum(arr[:, 0, 2] - 0.25, leg[:, :, :, 2].min((1, 2)) - 0.08)
            np.testing.assert_allclose(low, bottom, atol=tol, rtol=0)
            # Compare the first frame after each edit starts to full MuJoCo kinematics.
            import mujoco as mj

            env = ant.env
            env.data.qpos[:] = q[WARM + 1]
            mj.mj_forward(env.model, env.data)
            geoms = env.data.geom_xpos[2:]
            proximal = np.concatenate([np.repeat(arr[:, None, :1], 4, axis=1), leg[:, :, :2]], axis=2)
            np.testing.assert_allclose(
                ((proximal + leg) * 0.5)[WARM + 1].reshape(-1, 3), geoms, atol=tol, rtol=0
            )
            np.testing.assert_allclose(
                arr[:, 14, 2] - arr[:, 13, 2], 0.61 * vertical(q)[0], atol=2 * tol, rtol=0
            )


def test_no_silent_overflow_or_invalid_frames():
    for value in (np.nan, np.inf, 1e6, -1e6):
        with pytest.raises(ValueError):
            encode(np.full((1, 15, 3), value))
    with closing(Ant()) as ant:
        with pytest.raises(ValueError):
            geometry(ant.env, np.zeros((1, 15)))  # zero quaternion
