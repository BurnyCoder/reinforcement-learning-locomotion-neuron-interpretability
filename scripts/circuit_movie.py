"""Render the planned four-way example after independently replaying every outcome."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.circuit_movie import NAME, RATE, ROOT, SIZE, Contrast, choose, paths, verified
from publication.film import encode


def main():
    key, trials, items = verified(ROOT)
    selected = choose(items)
    panels = paths(ROOT, key, trials[selected["start"]], selected)
    film = Contrast(panels, selected, RATE)
    steps = [len(a["commands"]) for a in panels]
    log(f"Selected {selected}, steps {steps}, rendering {film.n} states")
    # Pause the preview when the third car stops. The active branch is still advancing.
    still = sorted(steps)[2]
    info = encode(
        Path("docs") / NAME, (film.frame(i) for i in range(film.n)), SIZE, film.n, still, RATE, 840
    )
    change = np.array([r["difference"] for r in items])
    info.update(
        name=NAME,
        selected=selected,
        visits=len(items),
        median=float(np.median(change)),
        negative=int((change < 0).sum()),
        positive=int((change > 0).sum()),
        tied=int((change == 0).sum()),
        initial=panels[0]["states"][0],
        steps=steps,
        hits=[p["hit"] for p in panels],
        commands=[float(p["commands"][0]) for p in panels],
    )
    save_json(ROOT / "movie.json", info)
    log(str(info))


if __name__ == "__main__":
    main()
