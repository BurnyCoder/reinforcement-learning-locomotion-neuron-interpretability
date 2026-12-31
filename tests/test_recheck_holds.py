"""Verify that reset pairing and exact midpoint tie handling survive roundoff."""

import numpy as np

from scripts.recheck_holds import comparison, median_choices


def test_math_tie_is_independent_of_float_rounding():
    # Adjacent representable values have no representable midpoint.
    x = np.array([np.nextafter(1.0, 2.0), 1.0, 0.0, 3.0])
    assert np.argmin(abs(x - np.median(x))) == 1
    assert median_choices(x, 1)["protocol"] == 0


def test_multiple_identical_medians_choose_first():
    assert median_choices(np.array([2, 1, 1, 1]), 1)["protocol"] == 1


def test_arms_are_averaged_before_control_contrasts():
    # Target, then eight peers and eight random directions, all on the same reset.
    values = np.array([[1, 10, *range(8), *range(8, 16)]])
    np.testing.assert_array_equal(comparison(values, 1), [[9, 6.5, -1.5]])
