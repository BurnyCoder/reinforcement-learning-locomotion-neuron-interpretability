"""Render the chosen PointMass trip from verified measurements alone."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import canonical_json
from locomotion.runtime import log, save_json
from publication.film import encode
from publication.point_movie import NAME, RATE, SIZE, evidence, frame, validate
from publication.point_report import load_point
from supplement.point_design import FREE, HOLD, ROOT


def main():
    data = load_point(ROOT, media=False)
    if "replicate" not in data:
        raise ValueError("Check the full replication before rendering")
    paths, source = evidence(ROOT, data)
    count = 1 + HOLD + FREE
    log(f"Rendering {count} PointMass poses from {source['path']}")
    frames = (frame(i, paths, data, source["span"]) for i in range(count))
    movie = encode(Path("docs") / NAME, frames, SIZE, count, HOLD, rate=RATE)
    save_json(ROOT / "movie.json", {**source, **movie})
    canonical_json(ROOT / "movie.json")
    log(str(validate(ROOT, data)))


if __name__ == "__main__":
    main()
