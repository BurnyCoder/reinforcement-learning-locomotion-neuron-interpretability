"""Exercise native fitting, symbolic replay and all comparisons with unequal layer widths."""

import numpy as np
import pytest

from locomotion.freeze import fingerprint
from locomotion.runtime import COUNT, read, save_json, save_npz
from publication.alternatives import formula
from transfer import ruleset
from transfer.trials import sample


def worlds(root):
    rng = np.random.default_rng(45)
    for split in ("discovery", "validation", "test"):
        n = COUNT[split]
        x = rng.normal(size=(n, 2))
        h0 = np.column_stack([x[:, 0], np.maximum(x[:, 1], 0), np.zeros(n)])
        h1 = np.column_stack([x[:, 1] ** 2, abs(x[:, 0])])
        path = root / split / "sample.npz"
        save_npz(path, obs=x, h0=h0, h1=h1, start=np.arange(n), action=np.zeros((n, 1)))
        save_json(
            path.with_name("summary.json"),
            {"complete": True, "pass": True, "widths": [3, 2], "sample_digest": fingerprint(path)},
        )


def test_basis_widths_and_constant_placeholders(tmp_path, monkeypatch):
    worlds(tmp_path)
    monkeypatch.setattr(ruleset, "BANKS", 3)
    monkeypatch.setattr(ruleset, "ALTERNATIVES", 2)
    root = tmp_path
    stats = ruleset.fit(root, "car-ars", None, 1)
    assert stats["varying"] == [2, 2]
    xt = sample(root, "test")
    y = ruleset.panel(root, "car-ars", xt)
    assert y.shape == (256, 10)
    np.testing.assert_array_equal(y[:, 2], 0)
    np.testing.assert_array_equal(y[:, 2], y[:, 7])
    np.testing.assert_allclose((y[:, :5] ** 2).sum(1), (y[:, 5:] ** 2).sum(1))
    row = read(root / "rules/layer-1.json")["formulas"][0]
    np.testing.assert_allclose(formula(xt["obs"], row), xt["h1"][:, 0], atol=1e-10)
    cells = ruleset.compare(root, "car-ars", 1)
    assert cells["primary"]["rotations"] == 3
    assert cells["secondary"]["symbolic"]["native"] > 0.65
    assert abs(cells["secondary"]["linear"]["delta"]) < 1e-10
    assert len(cells["units"]) == 5 and cells["units"][2]["constant"]
    assert cells == ruleset.compare(root, "car-ars", 1)
    with pytest.raises(ValueError):
        ruleset.compare(root, "car-ppo", 1)


def test_zero_dimensional_basis_and_deterministic_streams():
    assert ruleset.rotation("hopper", 0, 1, 7).shape == (0, 0)
    q = ruleset.rotation("hopper", 6, 1, 0)
    np.testing.assert_allclose(q.T @ q, np.eye(6), atol=1e-12)
    np.testing.assert_array_equal(q, ruleset.rotation("hopper", 6, 1, 0))
    assert not np.array_equal(q, ruleset.rotation("walker", 6, 1, 0))
