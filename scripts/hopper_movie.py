"""Encode a synchronized silent replay with the same renderer checks as Ant."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hopper_hold.design import ROOT
from locomotion.freeze import canonical_json
from locomotion.runtime import log, save_json
from publication.film import encode
from publication.hopper_movie import NAME, RATE, SIZE, evidence, frames


def main():
    q, result, meta = evidence(ROOT)
    count = q.shape[1]
    log(f"Rendering {count} poses per lane from {meta['path']}")
    movie = encode(Path("docs") / NAME, frames(q, result, meta), SIZE, count, count - 1, rate=RATE)
    save_json(ROOT / "movie.json", {**meta, **movie})
    canonical_json(ROOT / "movie.json")
    log(str(meta))


if __name__ == "__main__":
    main()
