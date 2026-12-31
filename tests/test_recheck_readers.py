"""Synthetic cases for the independent, inference-free checks."""

import numpy as np

from scripts.recheck_readers import credit, distinct_numeric_scores, overlap, project, tree


def test_unobservable_order_is_distinct_from_activation_tie():
    pairs = np.array([[[0.0], [-1e-8]], [[1.0], [1.000001]], [[0.0], [2.0]]])
    keys = np.array([[1, 0, 1], [1, -1, 0]])
    result = overlap(pairs, keys)
    assert result["identical_numeric_pairs"] == 2
    assert result["identical_text_pairs"] == 1
    assert result["identical_numeric_untied"] == 3
    assert result["identical_text_untied"] == 1
    np.testing.assert_array_equal(credit(keys[0], np.array([0, 1, -1])), [0, 0.5, 0])
    assigned = np.array([[0, 1, 1], [1, 0, 0]])
    filtered = distinct_numeric_scores(assigned, np.full_like(assigned, 0.5, dtype=float), result)
    assert filtered["pairs"] == 1
    assert filtered["native"]["gain"] == 0.5
    assert filtered["rotated"]["gain"] == -0.5


def test_tree_casts_inputs_before_branching():
    branch = {
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "feature": [0, -2, -2],
        "threshold": [1, -2, -2],
        "value": [0, 3, 5],
    }
    np.testing.assert_array_equal(tree(branch, np.array([[1 + 1e-9], [1.01]])), [3, 5])


def test_projection_is_signed_and_treats_zero_direction_as_zero():
    x = np.array([[[0, 0], [2, 1]], [[0, 3], [8, 7]]])
    np.testing.assert_array_equal(project(x, x[:, 0]), [[0, 1], [0, -4]])
    np.testing.assert_array_equal(project(x, np.ones((2, 2))), np.zeros((2, 2)))
