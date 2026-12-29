"""Counters for the separate full-trajectory check on discovery constants."""

import numpy as np
import pytest

from publication.activity_sampling import changed, layout, tally


def test_missing_a_short_pulse_does_not_make_a_neuron_inactive():
    # The sample includes both endpoints. A single intermediate frame can still be absent.
    x = np.array([[0, 2.0], [1e-10, 2.0], [0, 2.0]])
    sampled = x[[0, 2]]
    proof = tally([x, x[[0, 2]]], [sampled, sampled], [np.array([0, 2]), np.array([0, 1])])
    assert proof["frames"] == 5 and proof["sampled"] == 4
    np.testing.assert_array_equal(proof["lo"], [0.0, 2.0])
    np.testing.assert_array_equal(proof["hi"], [1e-10, 2.0])
    assert proof["first_change"] == [[0, 1], None]
    assert proof["trips"] == [1, 0]
    assert proof["different"] == [1, 0]


def test_first_departure_is_relative_to_discovery_even_if_new_split_is_constant():
    x = np.array([[7.0, 0.0], [7.0, 0.0]])
    out = tally([x], [x], [np.array([0, 1])], reference=np.array([1.0, 0.0]))
    assert out["first_change"] == [[0, 0], None]
    assert changed(out, sample=True) == [0] and changed(out) == [0]
    assert out["varying"] == [False, False]


def test_first_frame_only_and_an_empty_constant_set():
    x = np.empty((1, 0))
    p = tally([x], [x], [np.array([0])])
    assert p["frames"] == p["sampled"] == 1 and changed(p) == []


@pytest.mark.parametrize("bad", [np.array([[2, 1], [0, 2]]), np.array([[0, 2], [0, np.nan]])])
def test_inconsistent_or_invalid_sample_is_a_hard_failure(bad):
    with pytest.raises(ValueError):
        tally([np.array([[0, 2], [0, 2]])], [bad], [np.array([0, 1])])


def test_declared_layer_widths_and_first_frame_order():
    assert layout([3, 2], [0, 1, 4]) == [[0, 0], [0, 1], [1, 1]]
    with pytest.raises(ValueError):
        layout([3, 2], [5])


def test_counts_share_the_same_neuron_ids_and_reject_impossible_departures():
    from publication.activity_report import counts

    x = np.array([[0, 0], [1, 0], [0, 0]])
    y = np.array([[0, 1], [0, 0], [0, 0]])
    a = tally([x], [x[[0, 2]]], [np.array([0, 2])])
    b = tally([y], [y[[0, 2]]], [np.array([0, 2])])
    item = {
        "units": [[0, 0], [1, 0]],
        "reference": [0, 0],
        "splits": {"discovery": a, "validation": a, "test": b},
    }
    assert counts(item) == [2, 1, 1, 1, 1, 2]
    b["trips"][0] = 1
    with pytest.raises(ValueError):
        counts(item)
