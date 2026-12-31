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
    """Verify each real clip where it is displayed, including negative examples."""
    from pathlib import Path

    from locomotion.runtime import read
    from posture.selection import NAMES
    from publication.steering_gallery import gallery

    root = Path("results/ant-posture")
    data = {phase: read(root / phase / "summary.json") for phase in ("replicate", "bearings")}
    data["movies"] = read(root / "movies.json")["clips"]
    assert [clip["name"] for clip in data["movies"]] == ["ant-" + name for name in NAMES]
    page = gallery(None, data)
    for row, clip in zip(data["replicate"]["outcomes"], data["movies"], strict=True):
        assert page.count("docs/" + clip["name"] + ".gif") == 1
        (section,) = [s for s in page.split("\n#### ") if "docs/" + clip["name"] + ".gif" in s]
        assert clip["name"] + ".mp4" in section and clip["path"] in section
        assert ("**Did not pass.**" in section) == (not row["passed"])
        assert ("**Twice the sampled discovery maximum.**" in section) == row["candidate"]["above"]
    assert "Did not pass" in page and "twice" in page.lower() and "above" in page.lower()
    assert "<details" not in page
