"""Check archived unedited Ant trips from first principles, without model inference."""

import hashlib
import json
from pathlib import Path

import numpy as np


def audit(folder: Path) -> dict:
    """Verify all saved steps, including zero-action arrivals and censored failures."""
    summary = json.loads((folder / "summary.json").read_text())
    hits = 0
    for i in range(summary["starts"]):
        f = folder / "trips" / f"{i:04d}.npz"
        row = json.loads(f.with_name(f.stem + "-actor.json").read_text())
        if hashlib.sha256(f.read_bytes()).hexdigest() != row["trace_digest"]:
            raise ValueError(f"Trace changed at {f}")
        with np.load(f) as d:
            xy = np.vstack([d["xy"], d["final_xy"]]) if len(d["action"]) else d["xy"]
            distances = np.linalg.norm(xy - d["goal"], axis=1)
            if np.any(distances[:-1] <= 0.20) or (distances[-1] <= 0.20) != row["hit"]:
                raise ValueError(f"First-hit discrepancy at {f}")
            np.testing.assert_allclose(d["obs"][:, -2:], d["goal"] - d["xy"], atol=1e-10)
            np.testing.assert_allclose(d["reward"].sum(), row["return"])
            np.testing.assert_equal(d["action"].shape, (row["steps"], 8))
            np.testing.assert_equal(d["h"].shape, (max(1, row["steps"]), 4, 256))
            hits += int(row["hit"])
    return {"split": folder.name, "checked": summary["starts"], "hits": hits}


if __name__ == "__main__":
    for split in ("pilot", "discovery", "validation", "test"):
        folder = Path("results/ant-sb3") / split
        path = folder / "summary.json"
        if path.is_file() and json.loads(path.read_text())["complete"]:
            print(json.dumps(audit(folder)))
