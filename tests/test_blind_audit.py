"""Reproduce the H2 null without using held-out data or making model requests."""

import numpy as np
import pytest

from locomotion import language
from locomotion.runtime import save_json
from publication.blind import audit, gains, profile, verify_rows


def test_audit_cannot_read_partial_judgments(tmp_path):
    save_json(tmp_path / "language/summary.json", {"complete": False})
    with pytest.raises(ValueError, match="complete"):
        audit(tmp_path)


def test_common_rows_cover_distinct_resets():
    starts = np.repeat(np.arange(100), 2)
    rows = language.pairs(starts)
    verify_rows(starts, rows)
    rows[0, 0] = rows[1, 0]
    with pytest.raises(ValueError):
        verify_rows(starts, rows)


@pytest.mark.parametrize("sizes", [(4, 4), (5, 3), (300, 200)])
def test_independent_null_and_intervals_agree_with_fixed_shuffling(sizes):
    gen = np.random.default_rng(42)
    truth = gen.integers(-1, 2, size=(2 * sum(sizes), 32))
    predictions = gen.integers(-1, 2, size=truth.shape)
    direct, shuffled, result = gains(truth, predictions, widths=sizes)
    reference = language.points(truth, predictions)
    baseline = language.shuffled(truth, predictions, widths=sizes)
    np.testing.assert_equal(direct, reference)
    np.testing.assert_equal(shuffled, baseline)
    effects = (reference - baseline).reshape(2, sum(sizes), 32).mean(axis=1)
    original = language.intervals(*effects)
    for k in original:
        np.testing.assert_allclose(result[k], [original[k]["gain"], *original[k]["ci95"]])


def test_always_picking_one_side_shows_no_description_dependence():
    choices = np.ones((8, 32), int)
    truth = np.tile([1, -1] * 16, (8, 1))
    direct, shuffled, results = gains(truth, choices, width=4)
    np.testing.assert_equal(direct, shuffled)
    np.testing.assert_equal(results["difference"], [0, 0, 0])
    observed = profile(truth, choices, choices[0])
    assert observed["single_pattern_fraction"] == 1
    assert observed["same_as_absent"] == 1
    assert observed["untied"] == 256
    assert observed["always_first"] == 8
    choices[0, 0] = 0
    assert profile(truth, choices, choices[1])["always_first"] == 7
