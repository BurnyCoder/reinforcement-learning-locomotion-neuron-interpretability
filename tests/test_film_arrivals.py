"""Cross-check the film clocks and empirical first-arrival curves on the recorded trials."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.stats import ecdf

from locomotion.runtime import read
from publication.film_arrivals import by_time, first_hits
from publication.arrival_strip import figure
from publication.steering_gallery import ordered
from sustained.design import FREE, HOLD, WARM

END = WARM + HOLD + FREE


def test_last_decision_counts_but_a_timeout_at_the_same_step_does_not():
    result = by_time(np.array([1, HOLD + FREE, HOLD + FREE]), np.array([True, True, False]))
    assert result["total"] == 3 and result["half"] == END
    assert result["counts"][WARM] == 0 and result["counts"][WARM + 1] == 1
    assert result["counts"][-2:] == [1, 2]
    missed = by_time(np.full(2, HOLD + FREE), np.zeros(2, bool))
    assert missed["half"] is None and not any(missed["counts"])


@pytest.mark.parametrize(
    "steps,hits",
    [([0], [True]), ([HOLD], [False]), ([HOLD + FREE + 1], [True]), ([2.5], [True]), ([2], [1])],
)
def test_bad_clocks_and_partial_misses_are_rejected(steps, hits):
    with pytest.raises(ValueError):
        by_time(np.array(steps), np.array(hits))


def test_equal_weight_control_curves_and_film_markers():
    """Compare every time point to the ECDF with nonhits placed beyond the last frame."""
    studies = []
    for path in ("ant-hold", "ant-posture"):
        root = Path("results") / path
        study = {p: read(root / p / "summary.json") for p in ("replicate", "bearings")}
        movies = study["movies"] = read(root / "movies.json")["clips"]
        study["timing"] = first_hits(root, study["replicate"], movies)
        studies.append(study)
        times = []
        for i in range(study["replicate"]["n"]):
            with np.load(root / "replicate" / f"{i:03}.npz") as z:
                names = z["names"].tolist()
                times.append(np.where(z["arrival"], z["steps"] + WARM, END + 1))
                # The saved original, first random and held bodies include all post-warmup poses.
                for j, clip in enumerate(movies):
                    for tag, label in (
                        ("original", "original"),
                        (f"random{j}", f"{j}_random0"),
                        (f"full{j}", f"{j}_full"),
                    ):
                        poses = z[tag + "_state"]
                        near = np.flatnonzero(np.linalg.norm(poses[:, :2] - z["goal"], axis=1) < 0.20)
                        first = int(near[0]) + WARM if len(near) else END + 1
                        assert first == times[-1][names.index(label)]
        for j, clip in enumerate(movies):
            record = study["timing"][clip["name"]]
            for arm, prefix in (
                ("original", "original"),
                ("random", f"{j}_random"),
                ("full", f"{j}_full"),
            ):
                curve = record[arm]
                group = [i for i, name in enumerate(names) if name.startswith(prefix)]
                observations = np.array(times)[:, group].ravel()
                assert curve["total"] == len(observations)
                expected = ecdf(observations).cdf.evaluate(np.arange(END + 1))
                np.testing.assert_allclose(np.array(curve["counts"]) / curve["total"], expected)
                assert curve["half"] == next((i for i, x in enumerate(expected) if x >= 0.5), None)
    rows = ordered(*studies)
    chart = ElementTree.fromstring(figure(rows))
    assert [g.attrib["data-clip"] for g in chart.iter() if "data-clip" in g.attrib] == [
        r["clip"]["name"] for r in rows
    ]
    assert sum("data-arm" in g.attrib for g in chart.iter()) == 3 * len(rows)
