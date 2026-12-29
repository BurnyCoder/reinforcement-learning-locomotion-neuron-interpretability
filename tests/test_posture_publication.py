"""Keep incomplete and modified Ant films out of the public record."""

import hashlib
import json

import pytest

from publication.heldout import Results
from publication.posture import label, read_posture, summary


def test_pilot_only_and_incomplete_inputs(tmp_path):
    assert read_posture(tmp_path) == {}
    p = tmp_path / "pilot"
    p.mkdir()
    contents = b"original"
    f = p / "000.npz"
    f.write_bytes(contents)
    report = {
        "phase": "pilot",
        "complete": True,
        "hashes": {f.name: hashlib.sha256(contents).hexdigest()},
        "geometry_error": 3e-15,
        "identity_layers": 4,
        "starts": 1,
    }
    (p / "summary.json").write_text(json.dumps(report))
    data = read_posture(tmp_path)
    r = Results()
    summary(r, data)
    assert "identity" in " ".join(r.md).lower() and "3.00e-15" in " ".join(r.typ)
    f.write_bytes(b"edited")
    with pytest.raises(ValueError):
        read_posture(tmp_path)


def test_limb_and_sign_are_taken_from_the_frozen_channel():
    assert "3" in label({"name": "foot", "feature": 3, "sign": 1})
    assert "4" in label({"name": "hip", "feature": 12, "sign": -1})
    assert label({"name": "lean", "feature": 7, "sign": 1}) != label(
        {"name": "lean", "feature": 7, "sign": -1}
    )


def test_gallery_keeps_failed_outcomes_and_labels_excessive_dose():
    from posture.selection import NAMES
    from publication.posture_gallery import gallery

    rows = []
    clips = []
    for j, key in enumerate(NAMES):
        c = {
            "name": key,
            "layer": 1,
            "unit": j,
            "value": 1.5,
            "above": j == 1,
            "below": False,
            "level": "twice maximum" if j == 1 else "maximum",
            "feature": [0, 1, 5, 6, 8, 9, 13][j],
            "sign": 1,
        }
        test = {"mean": 0.125, "ci": [0.01, 0.22], "passed": j != 6, "lower": 0.01, "threshold": 0}
        rows.append(
            {
                "candidate": c,
                "name": key,
                "passed": j != 6,
                "tests": [test] * 3,
                "stable": 1.0,
                "arms": {"full": {"arrival": 0.75}, "original": {"arrival": 1.0}},
            }
        )
        clips.append({"title": key, "start": j, "name": "ant-" + key, "path": f"trials/{j}.npz"})
    data = {
        "replicate": {"n": 128, "outcomes": rows},
        "bearings": {"n": 64, "outcomes": rows},
        "movies": clips,
    }
    page = gallery(data)
    for clip in clips:
        assert page.count("docs/" + clip["name"] + ".gif") == 1
        assert clip["name"] + ".mp4" in page and clip["path"] in page
    assert "Did not pass" in page and "twice" in page.lower() and "above" in page.lower()
    assert "<details" not in page
