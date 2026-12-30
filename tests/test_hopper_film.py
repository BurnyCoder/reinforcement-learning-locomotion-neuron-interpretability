"""Check forward kinematics, selected reference arms and film timing."""

import numpy as np
import pytest

from publication.hopper_movie import indices, selection, segments


def test_timing_includes_final_and_initial_observation():
    ix = indices(1000, 0.008)
    assert len(ix) == 201 and ix[0] == 0 and ix[-1] == 1000
    assert np.all(np.diff(ix) == 5)
    with pytest.raises(ValueError):
        indices(1000, 0.009)


def test_select_closest_to_median_second_layer_only():
    data = {
        "per_start": {"original": [2.0, 2.0, 2.0, 2.0], "target-1": [1.0, 2.0, 4.0, 5.0]},
        "example": 1,
    }
    assert selection(data) == 1
    with pytest.raises(ValueError):
        selection({**data, "example": 2})


def test_upright_segments_and_ground_contact():
    # The archived asset has the torso at height 1.25 at its reference pose.
    x = np.array([0.0, 1.25, 0.0, 0.0, 0.0, 0.0])
    y = segments(np.stack([x, x + [1, 0, 0, 0, 0, 0]]))
    assert y.shape == (2, 4, 2, 2)
    np.testing.assert_allclose(y[0, 0], [[0.0, 1.45], [0.0, 1.05]])
    np.testing.assert_allclose(y[0, -1], [[-0.13, 0.1], [0.26, 0.1]], atol=1e-8)
    np.testing.assert_allclose(y[1] - y[0], np.broadcast_to([1.0, 0.0], y[0].shape))
