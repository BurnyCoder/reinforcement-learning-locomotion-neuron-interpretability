"""Synthetic, independent checks of the secondary Ant analyses."""

import numpy as np

from locomotion import secondary as sec
from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json, save_npz


def test_heading_and_goal_withholding():
    """A +90-degree body heading turns world +Y into local +X."""
    x = np.zeros((2, 29))
    x[0, 1] = 1
    x[1, 1:5] = [1, 0, 0, 1]  # Deliberately non-unit, but same heading.
    x[:, 13:15] = [2, 3]
    x[:, -2:] = [0, 5]
    body = sec.body_frame(x)
    np.testing.assert_allclose(body[0], x[0], atol=1e-12)
    np.testing.assert_allclose(body[1, -2:], [5, 0], atol=1e-12)
    np.testing.assert_allclose(body[1, 13:15], [3, -2], atol=1e-12)
    np.testing.assert_array_equal(x[:, -2:], [[0, 5], [0, 5]])
    assert sec.inputs(x, "no_goal").shape[1] == 27


def test_symbolic_recovers_two_terms_and_preserves_constant():
    """The search should recover a simple law and discard arbitrary tie terms."""
    rng = np.random.default_rng(535)
    x = rng.normal(size=(500, 3))
    x[:, 2] = 1
    y = np.column_stack((2 - 3 * x[:, 0] * x[:, 1] + abs(x[:, 1]), np.ones(500)))
    w = np.full(250, 1 / 250)
    model = sec.symbolic(x[:250], y[:250], w, x[250:], y[250:], w)
    assert model["selected"].tolist() == [2, 0]
    assert model["nodes"].max() < 15
    assert sec.evaluate(model, x, size=0).shape == y.shape
    np.testing.assert_allclose(sec.evaluate(model, x), y, atol=1e-10)
    # Validation outcomes may select another size but must never refit coefficients.
    changed = sec.symbolic(x[:250], y[:250], w, x[250:], np.zeros((250, 2)), w)
    np.testing.assert_array_equal(model["coef"], changed["coef"])
    np.testing.assert_array_equal(model["terms"], changed["terms"])


def test_random_relu_weighted_frequency():
    """Reachable fractions are matched exactly, including all-active and inactive."""
    x = np.arange(10.0).reshape(-1, 1)
    targets = np.array([0.0, 0.3, 0.5, 1.0])
    w = np.full(10, 0.1)
    state = sec.matched_relu(x, w, targets, bank=0)
    y = sec.relu_values(x, state)
    np.testing.assert_allclose(w @ (y > 0), targets, atol=1e-12)
    np.testing.assert_array_equal(y, sec.relu_values(x, sec.matched_relu(x, w, targets, bank=0)))
    assert np.all(y >= 0)


def test_secondary_archive_and_replay(tmp_path, monkeypatch):
    """Run all comparisons on tiny arrays and independently read a chosen rule."""
    rng = np.random.default_rng(91)
    monkeypatch.setattr(sec, "BANKS", 2)
    # This unit test uses a three-coordinate layer. Real archive validation has its own test.
    def tiny_sample(root, split):
        with np.load(root / split / "sample.npz") as archive:
            return dict(archive)
    monkeypatch.setattr(sec.rules, "sample", tiny_sample)
    for split in ("discovery", "validation", "test"):
        x = rng.normal(size=(96, 29))
        y = np.column_stack((x[:, 0] ** 2, np.maximum(x[:, -1], 0), np.zeros(len(x))))[:, None, :]
        save_npz(tmp_path / split / "sample.npz", obs=x, h=y, start=np.repeat(np.arange(24), 4))
        save_json(tmp_path / split / "summary.json", {
            "complete": True, "sample_digest": fingerprint(tmp_path / split / "sample.npz"),
        })
    result = sec.run(tmp_path, jobs=1)
    directory = tmp_path / "secondary"
    assert result["rotations"] == 2
    assert result["comparisons"]["symbolic"]["native"] > 0.5
    assert abs(result["comparisons"]["linear"]["delta"]) < 1e-9
    # Keep coefficients distinct from the per-start error series used for intervals.
    with np.load(directory / "basis-0-0.npz") as saved:
        assert saved["linear"].shape == (24,)
        assert saved["linear_weights"].shape == (30, 2)
        with np.load(tmp_path / "discovery" / "sample.npz") as data:
            target = data["h"][:, 0, :2]
        truth = (y[:, 0, :2] - target.mean(axis=0)) / target.std(axis=0)
        guess = np.column_stack((np.ones(len(x)), x)) @ saved["linear_weights"]
        mse = np.sum((truth - guess) ** 2, axis=1).reshape(24, 4).mean(axis=1)
        np.testing.assert_allclose(saved["linear"], mse, atol=1e-10)
    assert len(read(directory / "layer-0.json")["units"]) == 3
    np.testing.assert_allclose(sec.predict(directory, 0, 0, x), y[:, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(sec.predict(directory, 0, 2, x), np.zeros(len(x)))
    assert read(directory / "summary.json")["rotations"] == 2
