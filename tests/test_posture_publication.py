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
