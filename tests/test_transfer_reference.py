"""Distinguish a matching final command from matching the recorded computation."""

import numpy as np
import pytest

from transfer.actor import Trace
from transfer.reference import Comparison, bounds


def trace(magnitude=1):
    return Trace(
        np.array([1.0, 2.0]),
        (np.array([3.0, 4.0]), np.array([0.0])),
        np.array([3.0 * magnitude]),
        np.array([1.0]),
    )


def test_difference_before_clip_cannot_hide_behind_a_matching_motor():
    counter = Comparison()
    counter.observe(trace(), trace())
    assert counter.summary()["motors"] == 1
    assert counter.summary()["hidden_values"] == 3
    assert counter.summary()["pass"]
    counter.observe(trace(), trace(2))
    report = counter.summary()
    assert report["max_action_error"] == 0
    assert report["max_raw_error"] == 3
    assert not report["pass"]


def test_missing_hidden_layer_or_invalid_value_rejects_rows():
    t = trace()
    for data in (
        t._replace(hidden=t.hidden[:1]),
        t._replace(action=np.array([np.nan])),
        t._replace(raw=t.raw[None]),
    ):
        with pytest.raises(ValueError):
            Comparison().observe(t, data)
    assert not Comparison().summary()["pass"]


def test_parse_archived_space_checks_width_and_explicit_dtype():
    d = {"_shape": [2], "dtype": "float32", "low": "[-inf\n 0.]", "high": "[inf 1.]"}
    lo, hi = bounds(d)
    assert lo.dtype == np.float32
    np.testing.assert_array_equal(lo, [-np.inf, 0.0])
    np.testing.assert_array_equal(hi, [np.inf, 1.0])
    for change in ({"low": "[0.]"}, {"high": "[inf nan]"}, {"high": "[1 -2]"}, {"dtype": "int32"}):
        with pytest.raises(ValueError):
            bounds({**d, **change})
