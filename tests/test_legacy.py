"""Check the legacy source installation without importing Gym or a model."""

from pathlib import Path

import pytest

from transfer.legacy import paths, reference_version


@pytest.mark.parametrize(
    "index, expected", [(0, "1.5.1a8"), (1, "1.5.1a6"), (2, "1.7.0"), (5, "1.5.1a8")]
)
def test_version_map_and_isolation(index, expected, tmp_path):
    assert reference_version(index) == expected
    dirs = paths(index, root=tmp_path)
    assert dirs[0] == tmp_path / expected
    assert dirs[-1] == tmp_path / "common"
    assert all(Path(d).is_relative_to(tmp_path) for d in dirs)
    assert not list(tmp_path.iterdir())


def test_no_silent_fallback_for_unknown_archive():
    for index in (-1, 6):
        with pytest.raises(ValueError):
            reference_version(index)


def test_legacy_mujoco_isolation(tmp_path):
    """Keep the transfer reader out of Ant and PointMass."""
    for index in range(6):
        assert (tmp_path / "mujoco-2.3.3" in paths(index, tmp_path)) == (index in (3, 4))


def test_compiled_asset_only_for_hopper(tmp_path):
    from transfer.legacy import asset

    original = tmp_path / "gym-0.21.0/gym/envs/mujoco/assets"
    assert asset("hopper", root=tmp_path) == tmp_path / "hopper-210.xml"
    assert asset("hopper", original=True, root=tmp_path) == original / "hopper.xml"
    assert asset("swimmer", root=tmp_path) == original / "swimmer.xml"
    with pytest.raises(ValueError):
        asset("ant", root=tmp_path)


def test_hopper_reexport_preserves_anchors():
    """Check local frame, hinge and capsule at the source's reference pose."""
    from transfer.legacy import BASE, asset

    if not BASE.exists():
        pytest.skip("Optional Gym source has not been installed")
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(asset("hopper")))
    assert model.body("foot").pos == pytest.approx([0.13, 0, -0.35])
    assert model.joint("foot_joint").pos == pytest.approx([-0.13, 0, 0.1])
    assert model.geom("foot_geom").pos == pytest.approx([-0.065, 0, 0.1])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.joint("foot_joint").xanchor == pytest.approx([0, 0, 0.1])
    assert data.geom("foot_geom").xpos == pytest.approx([0.065, 0, 0.1])
