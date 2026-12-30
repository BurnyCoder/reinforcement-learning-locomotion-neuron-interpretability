"""One file per fresh body, with all four goal contexts shown in the same world frame."""

from contextlib import closing

import numpy as np

from locomotion.ant import Ant
from locomotion.freeze import fingerprint
from sustained.design import HOLD, WARM

from .replay import SCALE, encode, geometry, save


def export(base, result):
    """Use actual recorded decision times, including the last warm pose at time zero."""
    folder = base / "docs/poses"
    folder.mkdir(exist_ok=True, parents=True)
    with closing(Ant()) as ant:
        env = ant.env
        index = {
            "torso": float(env.model.geom_size[1, 0]),
            "limb": float(env.model.geom_size[2, 0]),
            "scale": SCALE,
            "dt": float(env.dt),
            "limit": HOLD,
            "warm": WARM,
            "example": result["example"],
            "rows": [],
            "contrasts": result["contrasts"],
        }
        for i, row in enumerate(result["by_body"]):
            raw = base / f"results/foot-goal/bodies/{i:03}.npz"
            digest = fingerprint(raw)
            if digest != result["hashes"][raw.name]:
                raise ValueError(f"Changed goal record {raw}")
            with np.load(raw, allow_pickle=False) as archive:
                q, w, steps, measures = (
                    archive[key] for key in ("qpos", "warm_state", "steps", "motion")
                )
            cases = []
            for h in range(2):
                goals = []
                for goal in range(2):
                    arms = []
                    for slot in (0, 2, 3):
                        end = int(steps[h, goal, slot])
                        series = np.concatenate((w[h, -1:, :15], q[h, goal, slot, :end]))
                        points = geometry(env, series)
                        heights = points[:, 3, 2] - index["limb"]
                        avg = float(measures[h, goal, slot, 1])
                        expected = np.pad(heights[1:], (0, HOLD - end), mode="edge").mean()
                        np.testing.assert_allclose(avg, expected, atol=1e-10, rtol=0)
                        arms.append(
                            {
                                "points": encode(points),
                                "end": end,
                                "mean": avg,
                                "trace": heights.round(6).tolist(),
                            }
                        )
                    goals.append(arms)
                cases.append(goals)
            item = {"index": i, "source": digest, "histories": cases}
            name = f"switch-{i:03}.json"
            sha = save(folder / name, item)
            index["rows"].append(
                {"file": name, "digest": sha, "effect": row[0], "east": row[1], "south": -row[2]}
            )
    save(folder / "switch.json", index)
