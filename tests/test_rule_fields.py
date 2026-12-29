"""Check the supplementary statistic separately from all controller outputs."""

from itertools import permutations

import numpy as np
import pytest

from supplement.rule_fields import extract, field_scores, orientation, verify_labels


def test_exact_field_names_no_substrings_or_extra_tokens():
    names = ["x", "y", "vx", "joint_rate_1", "joint_rate_10"]
    assert extract(names, "VX > y, joint_rate_10 and vx, never Xx") == [1, 2, 4]
    assert extract(names, "axis_x and vxy and joint_rate_11") == []


def test_equal_trip_weight_and_constants():
    # One long trip must not outweigh two shorter trips.
    x = np.array([[-1], [1]] * 6)
    y = x.copy()
    y[:8] *= -1
    signs = orientation(x, np.column_stack([y, np.ones(len(x))]), np.repeat([0, 1, 2], [8, 2, 2]))
    np.testing.assert_array_equal(signs, [[1], [0]])


def test_control_is_exact_average_over_shuffles_in_each_layer_and_basis():
    ranks = np.array([[1, -1, 0], [1, 1, -1]])  # fields x comparisons
    targets = np.array([[1, -1, 1], [-1, -1, 0], [1, 1, 1], [-1, 0, -1], [0, 0, 0], [1, 1, 1]])
    selected = [[0], [0, 1], [], [1], [0], [1]]
    signs = np.array([[1, -1], [-1, 1], [1, 1], [-1, 1], [0, 0], [1, 1]])
    actual, null, all_names = field_scores(signs, selected, [2, 1], targets, ranks)
    np.testing.assert_allclose(actual[0], [1, 1, 0.5])
    np.testing.assert_allclose(actual[2], 0.5)
    np.testing.assert_allclose(actual[4], 0.5)
    for indices in ([0, 1], [2], [3, 4], [5]):
        scores = []
        for perm in permutations(indices):
            block = []
            for unit, assignment in zip(indices, perm, strict=True):
                values = [
                    (1 + targets[unit] * ranks[j] * signs[unit, j]) / 2 for j in selected[assignment]
                ]
                block.append(np.mean(values, axis=0) if values else np.full(3, 0.5))
            scores.append(block)
        np.testing.assert_allclose(null[indices], np.mean(scores, axis=0))
    a, b, c = field_scores(signs, [[0, 1]] * 6, [2, 1], targets, ranks)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a, c)
    np.testing.assert_allclose(c, all_names)
    with pytest.raises(ValueError):
        field_scores(signs, selected, [3, 1], targets, ranks)


def test_label_verification_rejects_reuse_and_swapped_comparisons():
    starts = np.arange(128)
    from locomotion.language import pairs

    rows = pairs(starts)
    values = starts[:, None].astype(float)
    expected = np.sign(values[rows[:, 0]] - values[rows[:, 1]]).T
    verify_labels(values, starts, rows, expected)
    for wrong, truth in [
        (rows[:, ::-1], expected),
        (rows, -expected),
        (np.tile(rows[0], (32, 1)), expected),
    ]:
        with pytest.raises(ValueError):
            verify_labels(values, starts, wrong, truth)
