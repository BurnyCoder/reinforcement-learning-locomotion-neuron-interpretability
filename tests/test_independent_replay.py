"""The evidence checker must reject invalid inputs even if two arrays agree."""

import numpy as np
import pytest

from supplement.replay import discrepancy, exact, measure


def test_no_broadcasting_or_nonfinite_agreement():
    """A missing motor, NaN or empty trajectory cannot pass as a small difference."""
    for x, y in (([0.0], 0.0), ([np.nan], [np.nan]), ([], []), ([np.inf], [np.inf])):
        with pytest.raises(ValueError):
            discrepancy(x, y)


def test_absolute_tolerance_and_exact_trajectory():
    """Action rounding is bounded independently of magnitude. States require exact equality."""
    errors = {}
    measure(errors, "motor", [0.0], [1e-6])
    measure(errors, "motor", [0.0], [0.0])
    assert errors["motor"] == 1e-6
    with pytest.raises(ValueError):
        measure(errors, "motor", [1.0], [1.000002])
    with pytest.raises(ValueError):
        exact([1.0], [1.0 + 1e-12])
