"""Busiest whole-window GPU timer, distinct from a mean of per-second maxima."""

import pytest

from publication.usage import interval


def sample():
    return {
        "elapsed": 10,
        "logical": 16,
        "capacity": 1000,
        "work": {"score": {"cpu_seconds": 40, "resident_bytes": 100}},
        "engines": [
            {"name": "graphics", "start": 100, "end": 50000100, "ticks": 100000000},
            {"name": "copy", "start": 400, "end": 20000400, "ticks": 100000000},
        ],
    }


def test_busiest_engine_is_not_sum_of_overlapping_times():
    measured = interval(sample())
    assert measured["gpu"] == 50
    assert measured["work"]["score"] == {"cpu": 25, "ram": 10}
    assert measured["invalid"] == 0


@pytest.mark.parametrize("end", [0, 110000000])
def test_bad_timers_suppress_whole_gpu_estimate(end):
    row = sample()
    row["engines"][1]["end"] = end
    measured = interval(row)
    assert measured["gpu"] is None and measured["invalid"] == 1
    assert measured["work"]["score"]["cpu"] == 25
