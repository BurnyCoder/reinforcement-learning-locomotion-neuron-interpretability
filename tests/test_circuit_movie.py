"""Choose a demonstrative circuit suffix without filtering by success, sign or duration."""

import numpy as np
import pytest

from publication.circuit_movie import choose, frame_data, visits
from publication.circuit_replay import turns


@pytest.mark.parametrize(
    "positions, expected",
    [([1, 2, 1], [1]), ([1, 2, 2, 1, 2], [2, 3]), ([1, 1, 2, 2], []), ([2, 1, 1, 0, 1], [3])],
)
def test_last_pose_before_each_observed_reversal(positions, expected):
    """A pause before a reversal counts once. A stop at arrival is not a turn."""
    assert turns(np.array(positions)) == expected


def row(i, a, b):
    return {
        "index": i,
        "matched": {"steps": [3, 8]} if a else None,
        "arms": {"original": {"delay": a}, "small": {"delay": b}},
    }


def test_median_preserves_both_visits_in_stable_start_order():
    trials = [row(0, [], []), row(1, [2, 3], [1, 8]), row(2, [4, 5], [9, 0])]
    items = visits(trials, "small")
    assert [v["difference"] for v in items] == [-1, 5, 5, -5]
    assert choose(items) == items[0]
    assert choose(items[1:]) == items[1]
    with pytest.raises(ValueError):
        visits([row(0, [1], [2, 3])], "small")


def test_a_miss_is_not_an_arrival_and_terminal_frame_has_no_motor_value():
    states = np.array([[0.4, 0.01], [0.42, 0.02], [0.44, 0.02]])
    p = {"states": states, "commands": np.array([0.25, 0.125]), "hit": False}
    assert frame_data(p, 0) == (0.4, 0.01, 0.25, None)
    assert frame_data(p, 3) == (0.44, 0.02, None, "Time limit")
    assert frame_data({**p, "hit": True}, 2)[-1] == "Arrived"


def test_explanation_uses_the_same_illustration_and_reports_them_all():
    from pathlib import Path

    from publication.ars_report import assemble, preview

    root = Path("results/ars-circuit")
    if not (root / "movie.json").is_file():
        pytest.skip("No verified circuit film")
    d = assemble(root)
    m = d["movie"]
    paragraph = preview(d)
    row = m["selected"]
    assert f"start={row['start']}&visit={row['visit'] + 1}" in paragraph
    assert "Time limit" in paragraph
    for cmd in m["commands"]:
        assert f"{cmd:+.3f}" in paragraph
    assert str(m["negative"]) in paragraph and str(m["tied"]) in paragraph
    assert str(m["positive"]) in paragraph
    assert sum(m[k] for k in ("negative", "tied", "positive")) == m["visits"]
    assert f"{m['velocity_at_still']:+.4f}" in paragraph
    assert f"{m['push_at_still']:+.3f}" in paragraph
    assert "downhill" in paragraph and "partway through the same climb" not in paragraph
    # Check all filmed endpoints from observed velocities, independent of position changes.
    from locomotion.runtime import read
    from publication.circuit_movie import paths

    trial = read(root / "circuit/trials.json")[row["start"]]
    tracks = paths(root, d["choice"], trial, row)
    for arm, track in zip(m["turns"], tracks, strict=True):
        x, v = track["states"].T
        assert x[0] < -np.pi / 6 and v[0] > 0
        assert m["crossed"] == np.flatnonzero(x >= -np.pi / 6)[0]
        assert arm == np.flatnonzero(np.signbit(v[1:]) != np.signbit(v[:-1])).tolist()
    assert f"{tracks[-1]['states'][m['turns'][-1][0], 0]:+.3f}" in paragraph
