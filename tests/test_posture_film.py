"""An honest film must show the actual signed quantity and all three real trajectories."""

import numpy as np
import pytest

from publication.posture_film import annotated_value, interval, measurements, validate_clips


def test_time_series_uses_world_goal_axes_and_absolute_height():
    q = np.zeros((80, 29))
    q[:, 3] = 1
    q[:, 2] = 0.44
    q[:, 1] = np.arange(80)
    left = {"name": "left", "sign": 1, "feature": 0}
    lower = {"name": "crouch", "sign": 1, "feature": 5}
    np.testing.assert_array_equal(measurements(q, [1.0, 0.0], left), np.arange(80) - 4)
    np.testing.assert_equal(measurements(q, [1.0, 0.0], lower), 0.44)
    assert annotated_value(0.125, {"name": "inversion"}) == "+12.5 pp"
    assert annotated_value(-14.76, {"name": "hip"}) == "−14.8°"


def test_identical_scales_include_zero_and_all_paths():
    low, high = interval([np.arange(10), np.arange(-6, -1)])
    assert low <= -6 and high >= 9
    low, high = interval([np.full(40, 0.6)])
    assert low <= 0 and high > 0.6
    low, high = interval([np.zeros(1)])
    assert low < 0 and high > 0


def test_perspective_right_and_up_in_mujoco_camera_coordinates():
    from types import SimpleNamespace

    from publication.hold_scene import H, W, project

    cam = SimpleNamespace(
        pos=np.zeros(3),
        forward=np.array([0.0, 0.0, -1.0]),
        up=np.array([0.0, 1.0, 0.0]),
        frustum_center=0.0,
        frustum_near=1.0,
        frustum_top=1.0,
        frustum_bottom=-1.0,
    )
    np.testing.assert_allclose(project(cam, [0.0, 0.0, -2.0]), [W / 2, H / 2])
    np.testing.assert_allclose(project(cam, [1.0, 1.0, -2.0]), [W / 2 + H / 4, H / 4])


def test_mismatched_movie_manifest_rejected_before_publication(tmp_path):
    (tmp_path / "replicate").mkdir()
    (tmp_path / "replicate/summary.json").write_text("{}")
    (tmp_path / "movies.json").write_text('{"source":"stale","clips":[]}')
    with pytest.raises(ValueError):
        validate_clips(tmp_path, {"outcomes": []})
