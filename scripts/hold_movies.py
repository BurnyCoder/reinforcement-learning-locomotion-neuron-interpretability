"""Rebuild Ant videos, posters and README animations from the audited states only."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import fingerprint
from locomotion.runtime import log, read, save_json
from publication.film import encode
from publication.hold_layout import SIZE, Layout
from publication.hold_scene import camera
from publication.holds import read_study, source, unit
from sustained.design import HOLD, ROOT, WARM


def render(row, j, n):
    """Use the first direction, original arm and single-unit hold from the same raw file."""
    c = row["candidate"]
    p = ROOT / "replicate" / f"{row['illustration']:03d}.npz"
    with np.load(p) as f:
        data = source(f, j)
        ids = [f["names"].tolist().index(s) for s in ("original", f"{j}_random0", f"{j}_full")]
        pose = f["pose"][ids]
        stable = f["stable"][ids]
    with camera(data["goal"], data["axis"]) as (draw, dt):
        movie = Layout(data, row, j, n, dt)
        for q, ref in zip(movie.series, pose, strict=True):
            np.testing.assert_allclose(q[min(len(q) - 1, WARM + HOLD)], ref[j], atol=1e-10)
        name = "ant-" + c["name"]
        log(f"{unit(c)} rendering {movie.size} synchronized poses from {p}")
        frames = (movie.frame(i, draw) for i in range(movie.size))
        info = encode(Path("docs") / name, frames, SIZE, movie.size, WARM + HOLD, round(0.5 / dt))
    log(f"{name} decoded {info['frames']} frames, {info['seconds']} seconds")
    return {
        **info,
        "name": name,
        "index": c["index"],
        "start": row["illustration"],
        "path": p.as_posix(),
        "digest": fingerprint(p),
        "bare_seconds_per_pose": dt,
        "effect": c["sign"] * (pose[2, j] - pose[0, j]),
        "arrived": data["arrived"],
        "stable": stable,
        "decisions": [len(q) - 1 for q in data["state"]],
    }


def main():
    """Publish the manifest only after every format and source has been validated."""
    study = read_study(ROOT)
    trial = study["replicate"]
    digest = fingerprint(ROOT / "replicate/summary.json")
    if read(ROOT / "audit/replicate.json")["source"] != digest:
        raise ValueError("Check recorded arms before publication")
    clips = [render(r, j, trial["n"]) for j, r in enumerate(trial["outcomes"])]
    save_json(ROOT / "movies.json", {"source": digest, "clips": clips})


if __name__ == "__main__":
    main()
