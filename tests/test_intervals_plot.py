"""Check the line and estimate geometry, including negative values and zero-width intervals."""

from xml.etree import ElementTree as ET

import pytest

from publication.effects import plot


def test_interval_geometry_respects_zero_and_the_margin():
    doc = ET.fromstring(
        plot("Header", [("Overall", 0.03, -0.01, 0.07), ("Layer 1", -0.01, -0.01, -0.01)], 0.02)
    )
    points = doc.findall(".//*[@data-point]")
    x = [float(p.get("cx")) for p in points]
    zero = float(doc.find(".//*[@id='reference']").get("x1"))
    margin = float(doc.find(".//*[@id='margin']").get("x1"))
    assert x[1] < zero < margin < x[0]
    assert (x[0] - zero) / (margin - zero) == pytest.approx(1.5, rel=0.001)
    assert "Overall" in "".join(doc.itertext())


def test_no_margin_keeps_scale_and_rejects_bad_intervals():
    svg = ET.fromstring(plot("All zero", [("Zero", 0.0, 0.0, 0.0)]))
    assert svg.find(".//*[@id='margin']") is None
    with pytest.raises(ValueError):
        plot("Impossible", [("Incorrect", 0, -1, float("nan"))])
    with pytest.raises(ValueError):
        plot("Reversed", [("Incorrect", 0, 1, -1)])
