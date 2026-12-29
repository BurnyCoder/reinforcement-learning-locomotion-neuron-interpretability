"""Check exploratory deletion arithmetic against explicit drop-and-recompute."""

import numpy as np
import pytest

from publication.influence import influence


def test_single_deletion_uses_a_fresh_denominator_and_paired_rows():
    energy = np.array([[1.0, 2.0, 18.0], [2.0, 4.0, 3.0]])
    losses = np.array([[[1, 1, 7], [1, 1, 12], [2, 1, 15]], [[1, 1, 2], [0, 2, 2], [1, 3, 2]]])
    result = influence(energy, losses)
    expected = []
    for i in range(3):
        keep = np.arange(3) != i
        scores = 1 - losses[:, :, keep].sum(2) / energy[:, keep].sum(1)[:, None]
        expected.append(np.mean(scores[:, 0] - scores[:, 1:].mean(1)))
    np.testing.assert_allclose(result["deleted"], expected)
    assert result["energy_fraction"][0] == pytest.approx(18 / 21)
    assert result["largest_start"] == [2, 1]
    assert result["range"] == pytest.approx([min(expected), max(expected)])


def test_one_start_carrying_all_energy_is_flagged():
    with pytest.raises(ValueError):
        influence(np.array([[1.0, 0.0]]), np.ones((1, 2, 2)))
