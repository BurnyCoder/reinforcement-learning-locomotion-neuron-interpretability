"""Check independent replay of symbolic rules and invariance under orthogonal rotation."""

import numpy as np
import pytest

from publication.alternatives import complexity, formula, shared_energy


def test_replay_constants_and_three_term_types():
    x = np.array([[-3, 5], [2, 4.0]])
    # x0, x1, |x0|, |x1|, x0*x0, x0*x1, x1*x1
    row = {"bias": 7.0, "terms": [[2, 2], [5, -1]]}
    np.testing.assert_array_equal(formula(x, row), [28, 3])
    np.testing.assert_array_equal(formula(x, {"bias": 0.0, "terms": []}), [0, 0])
    with pytest.raises(ValueError):
        formula(x, {"bias": 0.0, "terms": [[7, 1]]})


def test_linear_control_compares_every_trip():
    original = np.arange(1, 9, dtype=float).reshape((2, 4))
    budgets = np.repeat(original[:, None, :], 5, axis=1)
    assert shared_energy(original, budgets) == 0
    budgets[1, 2, -1] += 1e-3
    with pytest.raises(ValueError):
        shared_energy(original, budgets)


def test_complexity_requires_minimum_admissible_size():
    measured = np.array([[0.9, 1, 1], [0.89, 0.8, 0.99], [0.895, 0.75, 0.9]])
    nodes = np.array([[1, 1, 1], [5, 7, 5], [11, 13, 9]])
    res = complexity(measured, nodes, np.array([0, 2, 2]), 0.01)
    assert res["count"] == [1, 0, 2]
    with pytest.raises(ValueError):
        complexity(measured, nodes, np.array([1, 2, 2]), 0.01)


def test_correlated_inputs_can_rotate_to_unequal_variances():
    """Rotating two axes at 45 degrees gives variances 1 +/- correlation."""
    from publication.alternatives import variances

    x = np.array([[-1, -1], [-1, -1], [1, 1], [1, 1], [-1, 1], [1, -1]], float)
    q = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    v = variances(x, np.arange(6), q)
    np.testing.assert_allclose(v, [4 / 3, 2 / 3])
    m = np.array([[1.0, 1.0], [0.99, 0.99], [0.99, 0.99]])
    complexity(m, np.array([[1, 1], [5, 5], [9, 9]]), np.array([0, 1]), 0.01 * v)
