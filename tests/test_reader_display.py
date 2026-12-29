"""Check the score and data actually shown for an audited blind comparison."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from publication.reader_display import pack, pattern_chart


def fixture():
    """Include a tie, an invalid choice, and a response gap below display precision."""
    values = np.array(
        [[[1, 1], [2, 1]], [[2, 3], [2, 1]], [[2, 1], [1, 1]], [[0, -1], [0.001, 0.0010000002]]],
        dtype=np.float32,
    )
    truth = np.array([[0, 1], [-1, 1], [1, 0], [1, -1]])
    predictions = np.array([[1, -1], [0, 1], [1, -1], [-1, -1]])
    absent = np.array([1, -1])
    return values, truth, predictions, absent


def test_pattern_order_ties_and_missing():
    values, labels, choices, absent = fixture()
    panel = pack(values, labels, choices, absent)
    assert panel["absent"] == "AB"
    assert panel["key"] == ["TA", "BA", "AT", "AB"]
    assert panel["answers"] == ["AB", "?A", "AB", "BB"]
    assert panel["accuracy"] == [0.25, 0.5, 0.75, 0.5]
    assert panel["native"]["actual"] == [0.25, 1.0]
    assert panel["native"]["reader"] == [0.5, 0.5]
    assert panel["rotated"]["actual"] == [1.0, 0.25]
    assert np.array_equal(np.array(panel["values"], np.float32), values)
    chart = ET.fromstring(pattern_chart({**panel, "batch": 1}))
    assert any("Pair" in s for s in chart.itertext())
    assert len(chart.findall(".//*[@data-response]")) == labels.shape[1] * 2


@pytest.mark.parametrize("bad", ["label", "invalid", "short", "empty", "nonfinite", "odd", "absent"])
def test_corrupt_archive_fails(bad):
    values, labels, choices, absent = fixture()
    if bad == "label":
        labels[1, 0] = 1
    if bad == "invalid":
        choices[0, 0] = 2
    if bad == "short":
        choices = choices[:-1]
    if bad == "empty":
        values = values[:, :0]
    if bad == "nonfinite":
        values[1, 0, 0] = np.nan
    if bad == "odd":
        values, labels, choices = values[:3], labels[:3], choices[:3]
    if bad == "absent":
        absent = absent[:-1]
    with pytest.raises(ValueError):
        pack(values, labels, choices, absent)
