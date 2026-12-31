"""Check the exact assumptions used to handle the Ant donor dependence."""

import numpy as np
import pytest

from supplement.forward_survival import lower_advantage
from supplement.goal_bound import interval


@pytest.mark.parametrize("donors", [[0, 2, 1], [1, 0, 0], [1, 2, 3]])
def test_invalid_goal_matching_rejected(donors):
    """Fixed points, multiple uses and missing donors violate the intended comparison."""
    with pytest.raises(ValueError):
        interval([1, 0, -1], donors)


def test_concentration_bound_covers_its_declared_tail_area():
    """Check the inverted inequality, and that both physical endpoints are respected."""
    donors = np.roll(np.arange(100), 1)
    low, high = interval(np.zeros(100), donors)
    assert 2 * np.exp(-2 * high**2 / (100 * (3 / 100) ** 2)) == pytest.approx(0.05)
    assert low == -high
    assert interval(np.ones(100), donors)[1] == 1
    assert interval(-np.ones(100), donors)[0] == -1


def test_no_zero_uncertainty_for_unanimous_pairs():
    """When every draw is a win, the exact one-sided binomial bound has a closed form."""
    assert lower_advantage(32, 32) == pytest.approx(2 * 0.025 ** (1 / 32) - 1)
    assert lower_advantage(0, 32) == -1
