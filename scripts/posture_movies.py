"""Render the seven frozen median-nearest examples after validating the replicated poses."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import fingerprint
from locomotion.runtime import log, read, save_json
from posture.geometry import aggregates, signals
from posture.selection import ROOT
from publication.film import encode
from publication.hold_layout import SIZE
from publication.hold_scene import camera
from publication.holds import source, unit
from publication.posture import label
from publication.posture_film import VIEW, Motion, overlay, validate_clips
from sustained.design import HOLD, WARM


def render(row, j, n):
    """Select the first random trajectory only. Include failed comparisons and all terminal events."""
    c = row["candidate"]
    p = ROOT / "replicate" / f"{row['example']:03d}.npz"
    with np.load(p, allow_pickle=False) as f:
        data = source(f, j)
        ids = [f["names"].tolist().index(s) for s in ("original", f"{j}_random0", f"{j}_full")]
        motion = f["motion"][ids]
        stable = f["stable"][ids]
    for q, ref in zip(data["state"], motion, strict=True):
        values = signals(q[WARM:], data["axis"])
        actual = aggregates(values[1 : HOLD + 1])
        actual[0] -= values[0, 0]
        np.testing.assert_allclose(actual, ref, atol=1e-10)
    effect = c["sign"] * (motion[2, c["feature"]] - motion[0, c["feature"]])
    np.testing.assert_allclose(effect, row["example_shift"], atol=1e-10)
    name = "ant-" + c["name"]
    with camera(data["goal"], data["axis"], elevation=VIEW[c["name"]], overlay=overlay(c)) as (
        draw,
        dt,
    ):
        movie = Motion(data, row, n, dt)
        log(f"{unit(c)} rendering {movie.size} synchronized poses from {p}")
        frames = (movie.frame(i, draw) for i in range(movie.size))
        info = encode(Path("docs") / name, frames, SIZE, movie.size, WARM + HOLD, round(0.5 / dt))
    log(f"{name} verified {info['frames']} frames, {info['seconds']} seconds")
    return {
        **info,
        "name": name,
        "title": label(c),
        "index": c["index"],
        "start": row["example"],
        "path": p.as_posix(),
        "digest": fingerprint(p),
        "seconds_per_pose": dt,
        "effect": effect,
        "arrived": data["arrived"],
        "stable": stable,
        "decisions": [len(q) - 1 for q in data["state"]],
    }


def main():
    report = read(ROOT / "replicate/summary.json")
    digest = fingerprint(ROOT / "replicate/summary.json")
    audit = read(ROOT / "audit/replicate.json")
    if (
        not audit["verified"]
        or audit["source"] != digest
        or report["lock"] != fingerprint(ROOT / "freeze.json")
    ):
        raise ValueError("Validate the paired trajectories and frozen selection first")
    clips = [render(r, j, report["n"]) for j, r in enumerate(report["outcomes"])]
    save_json(ROOT / "movies.json", {"source": digest, "clips": clips})
    validate_clips(ROOT, report)


if __name__ == "__main__":
    main()
