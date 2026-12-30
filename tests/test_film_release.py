"""Distinguish a recorded pose from a frozen frame and a hold average."""

from pathlib import Path
from urllib.parse import parse_qs, urlparse
from xml.etree import ElementTree

import numpy as np
import pytest

from locomotion.runtime import read
from publication.film_release import AFTER, RELEASE, attach, snapshots, summarize
from publication.release_notes import caption, clocks
from publication.release_plot import figure
from sustained.design import HOLD, WARM


def motion(n=50):
    """Ant drifting forward and to the right, with a yaw that crosses the branch cut."""
    q = np.zeros((n, 29))
    t = np.arange(n)
    q[:, 0], q[:, 1], q[:, 2] = t, -t, t / 100
    q[:, 3] = np.cos(np.radians(5 * t))
    q[:, 6] = np.sin(np.radians(5 * t))
    return q


def test_keep_a_terminal_observation_only_at_its_own_time():
    assert (RELEASE, AFTER) == (WARM + HOLD, WARM + HOLD + 5)
    assert snapshots(motion(), [1, 0], "delay") == [40, 45]
    assert snapshots(motion(49), [1, 0], "sideways") == [-40, None]
    assert snapshots(motion(45), [1, 0], "left") == [-40, None]
    assert snapshots(motion(44), [1, 0], "crouch") == [None, None]
    assert snapshots(motion(), [1, 0], "rotation") == pytest.approx([400, 450])
    assert snapshots(motion(), [1, 0], "crouch") == pytest.approx([0.44, 0.49])
    assert snapshots(motion(), [1, 0], "inversion") == [0, 0]


def test_pairs_do_not_depend_on_the_display_random_draw():
    # Keep one early purple finish, discard one early teal and one early orange.
    arms = [
        [[1, 2], [None, None], [0, 3]],
        [[2, 4], [9, 9], [3, 5]],
        [[2, None], [8, 8], [90, 90]],
        [[0, 3], [8, 8], [90, None]],
    ]
    d = summarize(arms, 12)
    assert d["n"] == 2 and d["total"] == 4
    assert d["gap"] == [0, 1]
    assert d["change"] == 1 and d["ci"] == [0, 2]
    assert d == summarize(arms, 12)
    constant = summarize([[[0, 0], [1, 1]]] * 3, 23)
    assert constant["change"] == 0 and constant["ci"] is None
    with pytest.raises(ValueError):
        summarize(arms[2:], 42)


@pytest.mark.parametrize("name", ["ant-hold", "ant-posture"])
def test_snapshots_align_with_every_original_film_and_its_release_time(name):
    folder = Path("results") / name
    study = {p: read(folder / p / "summary.json") for p in ("replicate", "bearings")}
    study["movies"] = read(folder / "movies.json")["clips"]
    attach(folder, study)
    for slot, clip in enumerate(study["movies"]):
        entry = clip["release"]
        assert entry["summary"]["total"] == study["replicate"]["n"]
        assert len(entry["bearings"]) == study["bearings"]["n"]
        assert len(entry["bearings"][0]) == 2
        sample = entry["replicate"][clip["start"]]
        assert caption(clip).startswith("**After release.**")
        for marker in ("4.40 s", "4.90 s", "2.20", "2.45", "+0.25 s"):
            assert marker in clocks(0.05, clip)
        with np.load(clip["path"]) as raw:
            for j, key in enumerate(("original", f"random{slot}", f"full{slot}")):
                q = raw[key + "_state"]
                actual = q[[HOLD, HOLD + 5]]
                k = clip["name"].removeprefix("ant-")
                if k == "crouch":
                    expected = actual[:, 2]
                elif k == "hip":
                    expected = np.degrees(actual[:, 7])
                elif k in ("sideways", "left", "delay"):
                    dx, dy = raw["axis"]
                    expected = (actual[:, :2] - q[0, :2]) @ ([dx, dy] if k == "delay" else [-dy, dx])
                else:
                    assert np.isfinite(sample[j]).all()
                    continue
                np.testing.assert_allclose(sample[j], expected, atol=1e-10, rtol=0)
        if name == "ant-hold" or k == "left":
            a = study["replicate"]["outcomes"][slot]["candidate"]
            sign = a["sign"] * (-1 if k == "delay" else 1)
            assert sign * (sample[-1][0] - sample[0][0]) == pytest.approx(clip["effect"])


def test_release_plot_links_are_real_complete_pairs():
    """Include every eligible row, show the selected start last and keep the sign convention."""
    root = Path("results/ant-posture")
    study = {p: read(root / p / "summary.json") for p in ("replicate", "bearings")}
    clips = study["movies"] = read(root / "movies.json")["clips"]
    attach(root, study)
    rows = [
        {"clip": c, "name": c["name"][4:], "candidate": r["candidate"]}
        for c, r in zip(clips, study["replicate"]["outcomes"], strict=True)
    ]
    svg = ElementTree.fromstring(figure(rows))
    for row in rows:
        if row["name"] not in ("hip", "left"):
            continue
        c = row["clip"]
        links = [parse_qs(urlparse(a.attrib["href"]).query) for a in svg.findall(".//{*}a")]
        starts = [int(q["start"][0]) for q in links if q["clip"] == [c["name"]]]
        pairs = np.array(c["release"]["replicate"], dtype=float)
        expected = np.flatnonzero(np.isfinite(pairs[:, [0, 2]]).all(axis=(1, 2)))
        assert sorted(starts) == expected.tolist()
        assert starts[-1] == c["start"]
        x, y = (pairs[expected, 2] - pairs[expected, 0]).T
        count = np.sum((x < 0) & (y > 0) if row["name"] == "hip" else y > x)
        assert f"{count} of {len(x)}" in "".join(svg.itertext())
