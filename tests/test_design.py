"""Tests use synthetic data, with no simulator, model or locked episode."""

import numpy as np

from locomotion import rules
from locomotion.report import render
from locomotion.rollouts import sample_index, summarize
from locomotion.runtime import seed


def test_independent_streams():
    assert (
        len(
            {
                seed(split, i, j)
                for split in ("discovery", "validation", "test", "pilot")
                for i in range(256)
                for j in range(3)
            }
        )
        == 3072
    )
    assert seed("test", 0, 0) == seed("test", 0, 0)


def test_sampling_uses_whole_trip_and_time_zero():
    assert sample_index(0).tolist() == [0]
    assert sample_index(5).tolist() == list(range(5))
    ix = sample_index(1000)
    assert len(set(ix)) == 32 and ix[0] == 0 and ix[-1] == 999


def test_genuinely_paired_arrival():
    data = {"actor": [1, 1, 1, 0], "shuffled": [0, 1, 0, 0]}
    stats = summarize(data)
    assert stats["success"]["actor"] == 0.75 and stats["gain"] == 0.5
    assert stats["ci"][0] <= 0.5 <= stats["ci"][1]


def test_constant_exclusion_and_equal_trip_weight():
    h = np.array([[[1.0, 0.0]], [[3.0, 0.0]], [[3.0, 0.0]], [[3.0, 0.0]]])
    stats = rules.statistics(h, np.array([0, 1, 1, 1]))
    np.testing.assert_allclose(stats["mean"], [[2.0, 0.0]])
    np.testing.assert_allclose(stats["std"], [[1.0, 0.0]])
    assert np.allclose(stats["positive"], [[1, 0]])


def test_rotation_matches_inverse_and_separate_fits():
    x = np.arange(80).reshape(40, 2) % 7
    z = np.column_stack([x[:, 0] > 3, x[:, 1] < 3]).astype(float)
    frames = np.repeat(np.arange(4), 10)
    q = rules.rotation(2, 1, 2)
    np.testing.assert_allclose(q.T @ q, np.eye(2), atol=1e-12)
    model, pred = rules.fit(x, z, x, frames)
    assert len(model) == 2
    np.testing.assert_allclose(pred, z)
    _, signed = rules.fit(x, -z[:, ::-1], x, frames)
    np.testing.assert_allclose(signed, -pred[:, ::-1])


def test_bootstrap_ratios_not_averages():
    base = np.array([[1.0, 3.0]])
    loss = np.array([[[1.0, 0.0], [1.0, 2.0], [1.0, 2.0]]])
    result = rules.intervals(base, loss)
    assert result["delta"] == 0.5
    assert result["native"] == 0.75
    assert result["rotated"] == 0.25


def test_offline_render_no_inference(tmp_path):
    render(tmp_path)
    assert (tmp_path / "docs" / "data.json").is_file()
    assert "Awaiting" in (tmp_path / "reports" / "summary.md").read_text(encoding="utf-8")


def test_refuse_mutated_sample(tmp_path):
    import pytest

    from locomotion.freeze import fingerprint
    from locomotion.runtime import save_json, save_npz

    path = tmp_path / "pilot" / "sample.npz"
    save_npz(path, obs=np.zeros((32, 29)), h=np.zeros((32, 4, 256)), start=np.arange(32))
    save_json(path.with_name("summary.json"), {"complete": True, "sample_digest": fingerprint(path)})
    assert len(rules.sample(tmp_path, "pilot")["obs"]) == 32
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        rules.sample(tmp_path, "pilot")
