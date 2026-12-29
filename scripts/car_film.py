"""Rebuild the illustrative MountainCar comparison directly from measured positions."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.car_control import sample
from publication.car_film import Race
from publication.film import encode
from publication.hold_layout import SIZE
from supplement.car_hold import ROOT


def main():
    report = sample(ROOT)["controls"]
    i, j = report["illustration"]
    paths = []
    for arm in ("original", "random", "held_zero"):
        folder = "controls" if arm == "random" else "replay"
        with np.load(ROOT / folder / f"{i:03d}.npz") as f:
            if not f[f"{j}_{arm}_hit"]:
                raise ValueError("The arrival labels require a flag hit")
            paths.append((f[f"{j}_{arm}_state"], f[f"{j}_{arm}_action"]))
    for s, a in paths:
        np.testing.assert_array_equal(s[0], paths[0][0][0])
        np.testing.assert_equal(len(s), len(a) + 1)
    rate = 10
    race = Race(paths, report, rate)
    name = "car-ars"
    log(f"Rendering {race.n} measured positions on {name} trip {i}, recipient {j}")
    frames = (race.frame(t) for t in range(race.n))
    info = encode(Path("docs") / name, frames, SIZE, race.n, len(paths[0][1]), rate)
    info.update(illustration=[i, j], decisions=[len(a) for s, a in paths], name=name)
    save_json(ROOT / "movie.json", info)
    log(str(info))


if __name__ == "__main__":
    main()
