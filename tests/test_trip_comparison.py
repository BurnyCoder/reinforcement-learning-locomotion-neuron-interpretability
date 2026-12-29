"""Artificial trials separate first-hit times from capped misses and check donor pairing."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from locomotion.runtime import read, save_json, seed
from publication.competence import arrival_chart, compare


def fixture(folder):
    """The last action may still count. A censored record with the same time does not."""
    rng = np.random.default_rng(seed("test", 0, 9))
    order = rng.permutation(4)
    for arm in ("actor", "shuffled", "zero", "random"):
        for i in range(4):
            hit = i == 0 or arm == "actor"
            steps = (0, 1, 25, 1000)[i] if hit else 1000
            start = 0.1 if i == 0 else 1.0
            end = 0.1 if hit else 1.0
            donor = int(order[np.flatnonzero(order == i)[0] - 1]) if arm == "shuffled" else None
            save_json(
                folder / f"{i:04d}-{arm}.json",
                {
                    "steps": steps,
                    "hit": hit,
                    "body_seed": seed("test", i),
                    "goal_seed": seed("test", i, 1),
                    "start_id": i,
                    "arm": arm,
                    "donor": donor,
                    "start_distance": start,
                    "end_distance": end,
                    "progress": start - end,
                    "return": 0.0,
                    "unhealthy": False,
                },
            )


def test_cumulative_first_hit_preserves_zero_and_misses(tmp_path):
    fixture(tmp_path)
    result = compare(tmp_path, "test", 4)
    assert result["steps"]["actor"] == [0, 1, 25, 1000]
    assert result["steps"]["random"] == [0]
    assert result["time_zero"] == 1
    assert result["gain"] == 0.75
    assert result["pairs"] == {"both": 1, "actor_only": 3, "shuffled_only": 0, "neither": 0}
    assert result["metrics"]["actor"]["progress"] == pytest.approx(0.675)
    assert result["metrics"]["zero"]["steps"] == 750
    document = ET.fromstring(arrival_chart(result))
    assert "1000" in "".join(document.itertext())


@pytest.mark.parametrize(
    "arm,key,value",
    [
        ("zero", "body_seed", 1),
        ("random", "steps", 990),
        ("actor", "end_distance", 0.8),
        ("shuffled", "donor", 2),
        ("random", "progress", 1),
    ],
)
def test_bad_row_cannot_pass(tmp_path, arm, key, value):
    fixture(tmp_path)
    file = tmp_path / f"0002-{arm}.json"
    save_json(file, {**read(file), key: value})
    with pytest.raises(ValueError):
        compare(tmp_path, "test", 4)
