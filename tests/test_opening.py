"""Keep the paper summary honest about the status of each comparison."""

from xml.etree import ElementTree

import pytest

from locomotion.runtime import save_json
from publication.opening import chart, summary, trials


def cases(tmp_path):
    """Two starts including one already at the target, under all four policies."""
    rates = {"actor": 1.0, "random": 0.5, "shuffled": 0.5, "zero": 0.5}
    for arm in rates:
        for i in [0, 1]:
            save_json(
                tmp_path / f"{i:04d}-{arm}.json",
                {
                    "arm": arm,
                    "start_id": i,
                    "body_seed": i,
                    "goal_seed": 200 + i,
                    "start_distance": 1.1 * i,
                    "steps": 0 if i == 0 else (7 if arm == "actor" else 1000),
                    "hit": i == 0 or arm == "actor",
                },
            )
    return {"complete": True, "starts": 2, "time_zero": 1, "success": rates}


def test_trial_matrix_has_one_mark_per_start_and_condition(tmp_path):
    pilot = cases(tmp_path)
    rows = trials(tmp_path, pilot)
    assert rows["actor"] == ["inside", "hit"]
    assert rows["random"] == ["inside", "miss"]
    marks = ElementTree.fromstring(chart(rows))
    assert len(marks.findall(".//*[@data-result]")) == 8
    pilot["success"]["zero"] = 1.0
    with pytest.raises(ValueError):
        trials(tmp_path, pilot)


def test_opening_separates_pilot_and_locked_conclusions(tmp_path):
    pilot = cases(tmp_path)
    assert "pilot" in summary({"pilot": pilot}).lower()
    assert "test" in summary({"pilot": pilot}).lower()
    outcome = {"native": 0.44, "rotated": 0.41, "delta": 0.03, "ci": [-0.01, 0.07]}
    early = summary({"pilot": pilot, "rules": outcome})
    assert "inconclusive" in early and "0.0300" in early
    outcome["ci"] = [0.007, 0.049]
    assert "supported" in summary({"pilot": pilot, "rules": outcome})
    outcome["ci"] = [-0.053, -0.002]
    outcome["delta"] = -0.021
    assert "contradicted" in summary({"pilot": pilot, "rules": outcome})
