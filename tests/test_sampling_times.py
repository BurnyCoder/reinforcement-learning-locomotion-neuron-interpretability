"""Check the alternative sampler against exhaustive enumeration on short trips."""

from itertools import combinations

import numpy as np
import pytest

from publication.sampling_times import capture, timing


def test_fully_missed_response_marks_time_and_preserves_late_events():
    from xml.etree import ElementTree as ET

    from publication.activity_plot import figure, statement

    row = {"units": [[1, 172]], "reference": [0.0], "splits": {}}
    for name in ("discovery", "validation", "test"):
        row["splits"][name] = {
            "frames": 2000,
            "starts": 2,
            "trips": [2],
            "different": [2],
            "timing": [
                {
                    "index": 0,
                    "hits": [[6, 1], [9, 1]],
                    "grid": 0,
                    "first_gap": 2,
                    "random": 0.06,
                    "gaps": [[32, 2]],
                }
            ],
        }
    assert "6 to 9" in statement(row)
    test = row["splits"]["test"]
    before = figure(row)
    assert "L1 U172" in before
    test["timing"][0]["hits"].append([999, 1])
    test["different"][0] += 1
    # The final frame is always sampled. An undetected change there is impossible.
    with pytest.raises(ValueError):
        figure(row)
    test["timing"][0]["hits"][-1] = [998, 1]
    after = figure(row)
    assert 'data-later="1"' in after and 'data-later="0"' in before
    assert ET.fromstring(after).tag.endswith("svg")
    with pytest.raises(ValueError):
        statement(row)


def test_match_every_legal_subsample_and_every_short_signal():
    # Keep both endpoints, then draw the same number of interior frames without replacement.
    for n in range(2, 9):
        for k in range(2, n + 1):
            selections = [(0, *rest, n - 1) for rest in combinations(range(1, n - 1), k - 2)]
            for count in range(n - 1):
                hit = set(range(1, count + 1))
                p = sum(bool(hit.intersection(s)) for s in selections) / len(selections)
                assert capture(n, k, count, False) == pytest.approx(p)
                assert capture(n, k, count + 1, True) == 1
    assert capture(1, 1, 1, True) == 1
    assert capture(1, 1, 0, False) == 0
    with pytest.raises(ValueError):
        capture(3, 4, 0, False)


def test_separate_the_initial_sampling_gap_from_later_misses_and_endpoint_hits():
    # One trip has an early pulse. A second has a late pulse. A third starts high.
    traces = [
        np.array(row)[:, None]
        for row in [[0, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [1, 0, 0, 0, 0, 0, 0]]
    ]
    indices = [np.array([0, 3, 6])] * 3
    r = timing(traces, indices, np.array([0]), 0)
    assert r["grid"] == 1 and r["first_gap"] == 2
    assert r["hits"] == [[0, 1], [1, 1], [2, 1], [4, 1]]
    assert r["random"] == pytest.approx(1 + 2 / 5 + 1 / 5)
    assert r["gaps"] == [[3, 3]]
