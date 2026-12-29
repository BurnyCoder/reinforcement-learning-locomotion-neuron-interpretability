"""Check the exploratory opposite-pass diagnostic against simple signs and ties."""

import numpy as np
import pytest

from publication.velocity_claims import DIRECTIONS, results, side_difference


def test_ordering_invariant_to_direction_and_row_order():
    """Each trip contributes a right-moving value minus a left-moving value."""
    obs = np.array([[[0, 0.01], [0.01, -0.02]], [[0.20, -0.03], [0.21, 0.04]]])
    values = np.array([[[5, 4], [1, 6]], [[1, 2], [5, 0]]])
    got = side_difference(obs, values)
    np.testing.assert_array_equal(got, [[4, -2], [4, -2]])
    np.testing.assert_array_equal(got, side_difference(obs[:, ::-1], values[:, ::-1]))
    obs[1, 0, 1] = 0.02
    with pytest.raises(ValueError):
        side_difference(obs, values)


def test_ties_and_uninformative_tree():
    """A tree that predicts a tie has half credit even when the response differs."""
    assert DIRECTIONS == {0: 1, 12: 1, 7: -1, 8: -1, 23: 1, 25: 1, 26: 1, 29: 1, 21: -1}
    effect = np.zeros((4, 32))
    effect[:, 8] = [-1, -2, 0, 0]
    effect[:, 0] = [-2, -1, -1, -1]
    result = results(effect, np.zeros((4, 16)))
    assert result[0]["accuracy"] == 0 and result[0]["delta"] == -1.25
    assert result[8]["accuracy"] == 0.75 and result[8]["untied"] == 1 and result[8]["ties"] == 2
    assert result[8]["tree"] == 0.5 and result[8]["delta"] == 0.75
    assert result[21]["untied"] is None and result[21]["tree"] is None
    assert result[21]["ci"] == [0.5, 0.5]
