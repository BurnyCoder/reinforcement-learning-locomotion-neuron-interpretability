"""Numerical counterexamples for the offline rule check."""

import importlib
from pathlib import Path

import numpy as np


def test_constant_fields_empty_lists_and_layer_specific_permutation(monkeypatch):
    """Empty descriptions earn half credit and do not borrow across layers."""
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("verify_rule_reconstruction")
    signed = np.array([[1], [1], [-1]])
    paired = module.name_gain(signed, [[0], [], [0]], [2, 1], np.ones((3, 1)), np.ones((1, 1)))
    np.testing.assert_array_equal(paired, [[0.25], [-0.25], [0.0]])
