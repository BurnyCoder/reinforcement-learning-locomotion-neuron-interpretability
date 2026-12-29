"""Check publication images with synthetic records, independently of simulator access."""

from PIL import Image
import pytest

from locomotion.figures import render_figures, signed_displacements


def test_donor_projection_uses_world_coordinates():
    """Motion along the donor axis is positive. Orthogonal motion contributes nothing."""
    trial = {"goal": [2, -3], "donor": [2, 4], "original": [[0, 0], [1, 1]],
             "edited": [[0, 0], [8, 1.25]], "random": [[0, 0], [1, 0.9]]}
    edited, perturbation = signed_displacements(trial)
    assert edited == pytest.approx([0.0, 0.25])
    assert perturbation == pytest.approx([0.0, -0.1])


def test_missing_pilot_and_offline_render(tmp_path):
    """A missing pilot produces no claims. A valid sample generates both PNGs."""
    render_figures(tmp_path, {})
    assert not (tmp_path / "docs" / "overview.png").exists()
    arms = {"actor": 0.75, "shuffled": 0.25, "random": 0.0, "zero": 0.0}
    metrics = {k: {"steps": 10, "progress": 0.0, "unhealthy": 0.0} for k in arms}
    example = {"id": 0, "xy": [[0, 0], [0, 0]], "goal": [0, 0], "frames": [0, 1],
               "obs": [[0] * 29], "h": [[0] * 1024], "action": [[0] * 8],
               "motors": [str(i) for i in range(8)]}
    pilot = {"starts": 4, "time_zero": 0, "metrics": metrics, "success": arms,
             "gain": 0.5, "ci": [-0.25, 1.0], "complete": True}
    render_figures(tmp_path, {"pilot": pilot, "example": example})
    for name, size in (("overview", (1600, 900)), ("poster", (3200, 4000))):
        with Image.open(tmp_path / "docs" / f"{name}.png") as image:
            assert image.size == size
            image.verify()
