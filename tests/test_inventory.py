"""Rebuild the public native-unit inventory from synthetic archived records."""

import json

import numpy as np
import pytest

from locomotion.inventory import inventory
from locomotion.runtime import save_json, save_npz


@pytest.fixture
def discovery(tmp_path):
    """Provide one branching tree, a nonzero constant and all remaining units."""
    path = tmp_path / "rules"
    mean = np.zeros((4, 256))
    std = np.zeros_like(mean)
    mean[0, :2] = [3, 5]
    std[0, 0] = 2
    save_npz(path / "stats.npz", mean=mean, std=std, positive=(mean > 0).astype(float))
    tree = {
        "left": [1, -1, 3, -1, -1], "right": [2, -1, 4, -1, -1],
        "threshold": [0.125, -2, -1.5, -2, -2], "feature": [27, -2, 13, -2, -2],
        "value": [0, -1, 0, 0.5, 2],
    }
    for layer in range(4):
        rules = [None] * 256
        if layer == 0:
            rules[0] = tree
        save_json(path / f"layer-{layer}.json", {
            "rules": rules, "mean": mean[layer], "std": std[layer],
        })
    return tmp_path


def test_native_inventory_and_inverse_scaling(discovery):
    """A rule must show every branch and every leaf in original activation units."""
    rows = inventory(discovery)
    assert len(rows) == 1024
    assert all((r["layer"], r["unit"]) == divmod(i, 256) for i, r in enumerate(rows))
    assert all(r["control"] is None and r["swap"] is None for r in rows)
    assert rows[0]["rule"].splitlines() == [
        "if goal_dx <= 0.125", "  activation = 1.0", "else", "  if vx <= -1.5",
        "    activation = 4.0", "  else", "    activation = 7.0",
    ]
    assert rows[1] == dict(
        layer=0, unit=1, positive=1.0, mean=5.0, std=0.0, rule="activation = 5.0",
        description=None, swap=None, control=None,
    )
    json.dumps(rows, allow_nan=False)


def test_qwen_partial_then_frozen(discovery):
    """Pilot, truncated and rotated replies cannot populate native descriptions."""
    path = discovery / "language"
    model = {"file": "Qwen3.5-4B.gguf"}
    reply = {"finish": "stop", "text": json.dumps({
        "rule": "Higher.", "exceptions": "None.", "prediction": "Larger.",
    })}
    save_json(path / "pilot" / "0001.json", reply)
    save_json(path / "write" / "model.json", model)
    save_json(path / "write" / "0000.json", reply)
    save_json(path / "write" / "0002.json", {**reply, "finish": "length"})
    save_json(path / "write" / "0003.json", {**reply, "text": "invalid"})
    save_json(path / "write" / "1024.json", reply)
    rows = inventory(discovery)
    assert rows[0]["description"] == "Higher. None. Larger."
    assert all(r["description"] is None for r in rows[1:])
    entries = [{"target": i, "description": ""} for i in range(2048)]
    entries[256]["description"] = "Frozen."
    entries[1024]["description"] = "Rotated."
    save_json(path / "frozen.json", {"writer": model, "entries": entries})
    rows = inventory(discovery)
    assert rows[256]["description"] == "Frozen."
    assert rows[0]["description"] is None


def test_discovery_only_paired_swaps(discovery):
    """All starts, both directions, permuted units and no averaging over other arms."""
    folder = discovery / "steering" / "discovery"
    summary = dict(phase="discovery", signature="sample", starts=2, planned_starts=2)
    for start in range(2):
        ids = np.arange(1024)
        if start:
            ids = ids[::-1]
        save_npz(
            folder / f"start_{start:03d}.npz", signature="sample", index=start,
            arm=np.array(["swap"] * 1024 + ["random"]),
            layer=np.r_[ids // 256, 0], unit=np.r_[ids % 256, 0],
            d5=np.stack([np.r_[ids + 2 * start + side, 9999] for side in (-2, 4)]),
        )
    save_json(folder / "summary.json", {**summary, "complete": False})
    assert all(row["swap"] is None for row in inventory(discovery))
    save_json(folder / "summary.json", {**summary, "complete": True})
    assert [row["swap"] for row in inventory(discovery)] == list(range(2, 1026))
    (folder / "start_001.npz").unlink()
    assert all(row["swap"] is None for row in inventory(discovery))
