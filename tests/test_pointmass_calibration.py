"""Known-rule validation must remain balanced, visible and isolated to PointMass."""

from pathlib import Path

import numpy as np
import pytest

from supplement.pointmass_calibration import adapter, panel_data, prepared
from transfer import lock, prompts


def sample():
    frame = np.tile(np.rint(np.linspace(0, 999, 32)).astype(int), 128)
    start = np.repeat(np.arange(128), 32)
    obs = np.zeros((len(frame), 4), dtype=np.float32)
    obs[frame < 100] = np.random.default_rng(42).standard_normal((512, 4))
    return {"start": start, "frame": frame, "obs": obs}


def test_full_generator_failure_and_strict_visible_order():
    data = sample()
    with pytest.raises(ValueError, match="Insufficient"):
        list(prompts.calibration("pointmass", data["obs"]))
    subset = prepared(data)
    assert subset.shape == (512, 4)
    panels = panel_data(data, prompts.calibration)
    assert len(panels) == 8 and sum(len(r[-1]) for r in panels) == 128
    for i, (statement, reverse, rows, key) in enumerate(panels):
        assert np.count_nonzero(key == 1) == 8 and statement != reverse
        assert (np.sign(rows[:, 0, i // 2] - rows[:, 1, i // 2]) * (-1) ** (i % 2) == key).all()
    data["obs"] *= 1e-10
    with pytest.raises(ValueError):
        panel_data(data, prompts.calibration)


def test_missing_start_and_changed_configuration_are_rejected(monkeypatch):
    data = sample()
    data["start"][:32] = 1
    with pytest.raises(ValueError):
        prepared(data)
    original = prompts.calibration
    monkeypatch.setattr(lock, "manifest", lambda root, prepare=False: {"sha256": {}})
    manifest = lock.manifest
    with adapter():
        assert lock.manifest(Path("car-ars")) == {"sha256": {}}
        assert original is not prompts.calibration
        assert len(list(prompts.calibration("car-ars", data["obs"][data["frame"] < 100, :2]))) == 4
    assert lock.manifest is manifest and prompts.calibration is original
