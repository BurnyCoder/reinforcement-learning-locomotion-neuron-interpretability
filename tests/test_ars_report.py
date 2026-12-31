"""Cross-check the reader-facing circuit table against immutable raw evidence."""

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from locomotion.runtime import read
from publication.ars_plot import figure
from publication.ars_report import assemble, brief, describe
from publication.heldout import Results

ROOT = Path("results/ars-circuit")


def test_no_fit_yet(tmp_path):
    assert not assemble(tmp_path)


def test_brief_separates_resets_from_capped_visits():
    """Unedited arrivals can be perfect even when an edited suffix times out."""
    controller = {"cost": {"total": 12}, "hits": 3, "starts": 3, "delay": {"mean": 5.0}}
    data = {
        "choice": "fit",
        "passed": True,
        "circuit": {"original": controller, "fit": {**controller, "error": {"mean": 0.02}}},
        "configs": {"fit": {"wire": [1, 2, 8]}},
        "suffix": {"circuit": {"original": {"n": 4, "held": 4}, "fit": {"n": 4, "held": 3}}},
    }
    caption = brief(data)
    assert "3 of 3 starts" in caption
    assert "1 of 4" in caption and "time limit" in caption


def test_published_selection():
    if not (ROOT / "audit/validation.json").exists():
        pytest.skip("No verified circuit run")
    d = assemble(ROOT)
    lock = read(ROOT / "freeze.json")
    assert d["choice"] == lock["choice"]
    for s in ("validation", "circuit"):
        if not (ROOT / "audit" / (s + ".json")).exists():
            continue
        direct = read(ROOT / s / "summary.json")
        for arm, r in direct.get("results", direct).items():
            m = d[s][arm]
            assert m["failed"] == r["failed"]
            assert m["hits"] == r["hits"]
            assert m["cost"] == r["cost"]
    r = Results()
    describe(r, d)
    assert lock["choice"] in brief(d)
    image = ET.fromstring(figure(d))
    assert "validation" in "".join(image.itertext()).lower()
    for arm in d["validation"]:
        assert arm in "\n".join(r.md)
    assert ("circuit" in d) == (ROOT / "audit/circuit.json").exists()
