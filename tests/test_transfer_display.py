"""Check the evidence shown beside the sampled neuron trace."""

from pathlib import Path

import numpy as np
import pytest

from locomotion.freeze import fingerprint
from locomotion.runtime import save_json, save_npz
from publication.transfer_motion import paths, rate_note


def test_perfect_pilot_still_has_uncertainty():
    """Exact marginal limits differ from a degenerate paired bootstrap."""
    text = rate_note({"actor": {"arrived": 32, "starts": 32}, "zero": {"arrived": 0, "starts": 32}})
    assert "89.11%" in text and "10.89%" in text
    assert "marginal" in text
    with pytest.raises(ValueError):
        rate_note({"actor": {"arrived": 33, "starts": 32}})


def example(root: Path, arm: str, x, final=False):
    """Keep actual state indexes and a separate terminal point even for short arms."""
    stage = "pilot" if arm == "actor" else "controls"
    out = root / stage
    f = out / arm / "0000.npz"
    p = out / "summary.json"
    arr = np.zeros(len(x), bool)
    arr[-1] = final
    save_npz(
        f,
        seed=5,
        index=0,
        key="car-ars",
        arm=arm,
        state=np.column_stack([x, np.zeros(len(x))]),
        arrived=arr,
        fell=np.zeros(len(x), bool),
    )
    from locomotion.runtime import read

    record = read(p) if p.exists() else {"key": "car-ars", "files": {}}
    record["files"][arm + "/0000.npz"] = fingerprint(f)
    save_json(p, record)
    return f


def test_against_same_time_only(tmp_path):
    """After an early end, never draw a stationary continuation."""
    folder = tmp_path / "car-ars"
    example(folder, "actor", [-0.5, -0.4, -0.3, 0.1, 0.45], True)
    result = paths(folder, [0, 1, 3])
    assert list(result) == ["actor"]
    assert result["actor"]["frame"] == [0, 1, 2, 3, 4]
    assert result["actor"]["arrived"] and result["actor"]["xy"][-1] == [0.45, 0.0]
    example(folder, "zero", [-0.5, -0.45, -0.4])
    f = example(folder, "random", [-0.5, -0.4, -0.3, -0.4, -0.5, -0.6])
    runs = paths(folder, [0, 1, 3])
    assert runs["zero"]["frame"] == [0, 1, 2] and runs["random"]["frame"][-1] == 5
    with pytest.raises(ValueError):
        paths(folder, [0, 4])
    f.write_bytes(b"edited")
    with pytest.raises(ValueError):
        paths(folder, [0, 1, 3])


def test_reject_different_start(tmp_path):
    folder = tmp_path / "car-ars"
    example(folder, "actor", [-0.5, -0.4])
    example(folder, "zero", [-0.6, -0.5])
    example(folder, "random", [-0.5, -0.6])
    with pytest.raises(ValueError):
        paths(folder, [0])
