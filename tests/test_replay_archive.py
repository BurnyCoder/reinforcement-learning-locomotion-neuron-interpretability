"""Check the alternative start links and the independent analytic pose audit."""

from pathlib import Path

import numpy as np
import pytest
from publication.replay_audit import analytic, verify_arm

from locomotion.runtime import read
from publication.clip_notes import foot_cases


def test_extremes_and_nearest_median_are_explicit():
    data = read(Path("results/ant-posture/bearings/summary.json"))
    slot = next(i for i, row in enumerate(data["outcomes"]) if row["name"] == "foot")
    text = foot_cases(data, slot)
    all_values = [a[slot][0] for a in data["values"]]
    median = np.median(all_values)
    ids = [
        all_values.index(x)
        for x in (min(all_values), min(all_values, key=lambda x: abs(x - median)), max(all_values))
    ]
    for i in ids:
        assert f"?clip=ant-foot&set=bearings&start={i})" in text
    assert "extremes" in text and "median" in text
    assert f"{sum(x < 0 for x in all_values)}" in text


def test_analytic_check_rejects_changed_limb_and_wrong_arrival():
    name = "ant-posture-bearings-055"
    data = read(Path("docs/poses") / (name + ".json"))
    with np.load(Path("results/ant-posture/bearings/055.npz")) as raw:
        q = np.vstack((raw["warm"][:-1, :15], raw["full1_state"][:, :15]))
    arm = data["arms"]["full1"]
    p = analytic(q)
    assert p.shape == (len(q), 15, 3)
    assert verify_arm(arm, q, data["goal"], 1000) <= 0.000501
    for changed in ({"hit": not arm["hit"]}, {"end": arm["end"] - 1}):
        with pytest.raises(ValueError):
            verify_arm({**arm, **changed}, q, data["goal"], 1000)
    q[2, 7] += 0.02
    with pytest.raises(ValueError):
        verify_arm(arm, q, data["goal"], 1000)
