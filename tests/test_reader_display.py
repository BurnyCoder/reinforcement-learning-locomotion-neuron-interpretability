"""Check the score and data actually shown for an audited blind comparison."""

from xml.etree import ElementTree as ET

import numpy as np
import pytest

from publication.reader_display import assignment_limits, pack, pattern_chart


def test_assignment_ceiling_handles_invalid_and_tied_decisions():
    from locomotion.language import points, shuffled

    _, labels, choices, _ = fixture()
    result = assignment_limits(labels, choices, [2])
    real = points(labels, choices) - shuffled(labels, choices, widths=[2])
    for k, actual in zip(("native", "rotated"), np.split(real, 2), strict=True):
        assert result[k]["gain"] == pytest.approx(actual.mean())
        assert abs(actual.mean()) <= result[k]["bound"] + 1e-12
    fixed = assignment_limits(labels, np.ones_like(labels), [2])
    assert fixed["native"]["bound"] == fixed["rotated"]["bound"] == 0
    assert fixed["native"]["gain"] == fixed["rotated"]["gain"] == 0


def test_assignment_bound_is_tight_for_the_best_possible_labels():
    results = assignment_limits(np.array([[1], [-1], [1], [-1]]), np.array([[1], [-1], [-1], [1]]), [2])
    assert 0 < results["native"]["bound"] == results["native"]["gain"]
    assert 0 < results["rotated"]["bound"] == -results["rotated"]["gain"]


def test_omitting_a_batch_keeps_every_target_and_the_same_shuffles():
    from locomotion.language import points, shuffled

    _, labels, choices, _ = fixture()
    labels = np.tile(labels, (1, 3))
    choices = np.tile(choices, (1, 3))
    choices[:, 2:4] *= -1
    result = assignment_limits(labels, choices, [2], batch=2)
    real = points(labels, choices) - shuffled(labels, choices, widths=[2])
    for k, actual in zip(("native", "rotated"), np.split(real, 2), strict=True):
        check = [np.delete(actual, [j, j + 1], axis=1).mean() for j in (0, 2, 4)]
        np.testing.assert_allclose(result[k]["omit_request"], check, atol=1e-14)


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
