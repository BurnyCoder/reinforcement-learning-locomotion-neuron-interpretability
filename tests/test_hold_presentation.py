"""Display only verified results. Preserve every arm and label the selection stage."""

import numpy as np
import pytest

from locomotion.runtime import save_json
from publication.heldout import Results
from publication.holds import heading, read_study, source, summary


def test_screen_only_has_no_claim(tmp_path):
    root = tmp_path / "ant-hold"
    assert not read_study(root)
    c = {
        "layer": 0,
        "unit": 14,
        "level": "maximum",
        "value": 3.0,
        "screen_mean": -0.7,
        "screen_sd": 0.3,
        "sign": -1,
        "name": "sideways",
        "diagnostic": False,
        "index": 14,
        "below_minimum": False,
    }
    save_json(
        root / "screen/summary.json",
        {
            "complete": True,
            "phase": "screen",
            "candidates": [c],
            "contrasts": 1,
            "n": 1,
            "hashes": {},
            "stable_fraction": 0.75,
        },
    )
    info = read_study(root)
    assert heading(c) == "Rightward shift"
    r = Results()
    summary(r, info)
    text = " ".join(r.md)
    assert "L0 U14" in text and "Discovery" in text and "replicated" not in text
    assert "replicate" not in info
    save_json(
        root / "replicate/summary.json",
        {"complete": True, "phase": "replicate", "lock": "changed", "hashes": {}},
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        read_study(root)


def test_same_time_early_arrival_and_first_direction():
    x = np.arange(87.0).reshape(3, 29)
    f = {"warm": x, "goal": np.array([3, 5]), "axis": np.array([1.0, 0.0])}
    for arm, m in (("original", 3), ("random2", 1), ("full2", 2)):
        f[arm + "_state"] = np.vstack((x[-1:], x[:m]))
        f[arm + "_actions"] = np.ones((m, 8))
        f[arm + "_hit"] = m < 3
    d = source(f, 2)
    assert [len(v) for v in d["state"]] == [6, 4, 5]
    assert d["arrived"] == [False, True, True]
    np.testing.assert_equal(d["state"][0][:3], x)
    f["random2_state"][0, 0] += 1
    with pytest.raises(ValueError):
        source(f, 2)
