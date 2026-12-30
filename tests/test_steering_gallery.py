"""Verify the display rule without making any new statistical decisions."""

import copy
import re
from pathlib import Path

from locomotion.runtime import read
from publication.steering_gallery import evidence_key, gallery, ordered


def records():
    """Load the historical summaries without rerunning the costly simulation."""

    def source(name):
        base = Path("results") / name
        d = {s: read(base / s / "summary.json") for s in ("replicate", "bearings")}
        d["movies"] = read(base / "movies.json")["clips"]
        return d

    return source("ant-hold"), source("ant-posture")


def test_order_follows_strength_in_both_studies_without_mutation():
    original, new = records()
    before = copy.deepcopy([original, new])
    rows = ordered(original, new)
    assert [r["name"] for r in rows] == [
        "crouch",
        "hip",
        "delay",
        "lean",
        "left",
        "rotation",
        "sideways",
        "foot",
        "spring",
        "inversion",
    ]
    assert [r["tier"] for r in rows] == [0, 0, 1, 1, 2, 2, 2, 2, 4, 4]
    assert before == [original, new]
    assert len({r["candidate"]["index"] for r in rows}) == len(rows)


def test_failed_original_gate_and_dose_caveats_override_impressive_means():
    old, new = records()
    row = ordered(old, new)[0]
    assert evidence_key({**row, "passed": False})[0] == 4
    assert evidence_key({**row, "extrapolated": True})[0] == 1
    assert evidence_key({**row, "broad_stable": 0.89})[0] == 1
    assert evidence_key({**row, "broad": {"ci": [0, 9999]}})[0] == 2
    assert evidence_key({**row, "broad": {"ci": [row["cutoff"], 9999]}})[0] == 1


def test_all_illustrations_bound_to_pose_links_in_evidence_order():
    old, new = records()
    from publication.car_control import sample

    car = sample(Path("results/car-hold"))
    text = gallery(old, new, car)
    names = re.findall(r"\(docs/([a-z-]+)\.gif\)", text)
    expected = ["ant-" + r["name"] for r in ordered(old, new)]
    expected.insert(-2, "car-ars")
    assert names == expected
    for study in (old, new):
        for clip in study["movies"]:
            assert clip["path"] in text and clip["name"] + ".mp4" in text
    assert "post hoc" in text.lower()
    assert "full circle" in text.lower()
    assert "twice" in text.lower()


def test_films_link_each_held_unit_to_its_original_writer_examples():
    from publication.car_control import sample
    from publication.point_report import load_point

    old, new = records()
    car = sample(Path("results/car-hold"))
    point = load_point(Path("results/point-hold"))
    text = gallery(old, new, car, point)
    for row in ordered(old, new):
        c = row["candidate"]
        expected = 256 * c["layer"] + c["unit"]
        assert c["index"] == expected
        line = next(
            s for s in text.splitlines() if row["clip"]["name"] + ".mp4" in s and s.startswith("[MP4]")
        )
        assert f"?example=ant-sb3.{expected}#rule-fields" in line
    assert f"?example=car-ars.{car['controls']['candidate']['unit']}#rule-fields" in text
    for c in point["choices"]:
        assert c["layer"] == 1
        assert f"?example=pointmass.{300 + c['unit']}#rule-fields" in text


def test_point_movie_has_a_fixed_target_and_does_not_displace_broad_evidence():
    from publication.point_report import load_point

    row = load_point(Path("results/point-hold"))
    if not row.get("clip"):
        import pytest

        pytest.skip("PointMass film absent")
    old, new = records()
    text = gallery(old, new, point=row)
    assert text.count("docs/point-directions.gif") == 1
    assert row["clip"]["path"] in text
    assert text.index("ant-lean.gif") < text.index("point-directions.gif") < text.index("ant-left.gif")
    assert "fixed target" in text.lower()


def test_each_example_opens_its_own_study_and_recording():
    """The evidence order interleaves studies. A row number cannot identify a recording."""
    old, new = records()
    text = gallery(old, new)
    for row in ordered(old, new):
        clip = row["clip"]
        (line,) = [line for line in text.splitlines() if clip["path"] in line]
        assert f"?clip={clip['name']}#{row['source']})" in line
        assert f"replay.html?clip={clip['name']})" in line
        assert f"Recorded start {clip['start']:03d}" in line
        assert f"{clip['name']}.mp4" in line
    expected = len(old["movies"]) + len(new["movies"])
    assert text.count("[Inspect this trial]") == text.count("[Replay other starts]") == expected
