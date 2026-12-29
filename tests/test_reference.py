"""Tests for the independent SB3 comparison, without policy or test-data access."""

import numpy as np
from locomotion.parity import error_summary


def test_tolerance_is_strict_and_per_decision():
    # Several offending motors in one row count as only one failed decision.
    delta = np.array([[0, 1e-6], [1.1e-6, -1.2e-6], [0, -9e-7]])
    record = error_summary(delta)
    assert record["decisions"] == 3
    assert record["outside"] == 1
    assert record["max_abs"] == 1.2e-6
    assert record["motor_values"] == 6
