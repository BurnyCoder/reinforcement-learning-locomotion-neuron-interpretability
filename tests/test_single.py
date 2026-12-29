"""Explore batching with frozen inputs and synthetic outputs, never a new main decision."""

import numpy as np
import pytest

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json
from supplement.single import paired_changes, prepare


def example(batch):
    """Match the independently reconstructed signed-rule summaries."""
    return {
        "batch": batch,
        "valid": 384,
        "passed": batch == 1,
        "reversed_equal": 8 if batch == 1 else 120,
        "accuracy": {"exact": 0.875 if batch == 1 else 0.5, "wrong": 0.25, "absent": 0.5},
        "panels": [
            {
                "field": str(i // 2),
                "higher_for": "smaller" if i % 2 else "larger",
                "exact": 0.875 if batch == 1 else 0.5,
            }
            for i in range(8)
        ],
    }


def test_paired_change_is_single_minus_original():
    result = paired_changes(example(8), example(1))
    assert result["exact_change"] == 0.375
    assert result["supplement_allowed"]
    assert result["reversal_changes"] == {"original": 8, "single": 120}
    assert [g["exact_change"] for g in result["groups"]] == [0.375] * 8
    failed = example(1)
    failed["passed"] = False
    assert not paired_changes(example(8), failed)["supplement_allowed"]


def test_reject_misaligned_inputs():
    second = example(1)
    second["panels"].reverse()
    with pytest.raises(ValueError):
        paired_changes(example(8), second)
    with pytest.raises(ValueError):
        paired_changes(example(1), example(8))


def test_isolated_input_copies_and_pin(tmp_path):
    primary, output = tmp_path / "main", tmp_path / "single"
    save_json(
        primary / "language/reader.json", {"batch_pairs": 8, "file": "ant-gemma", "template": "frozen"}
    )
    sample = primary / "validation/sample.npz"
    sample.parent.mkdir()
    np.savez(sample, obs=np.zeros((4, 29)))
    save_json(
        sample.with_name("summary.json"), {"complete": True, "sample_digest": fingerprint(sample)}
    )
    prepare(primary, output)
    assert read(primary / "language/reader.json")["batch_pairs"] == 8
    assert read(output / "language/reader.json") == {
        "batch_pairs": 1,
        "file": "ant-gemma",
        "template": "frozen",
    }
    assert fingerprint(output / "validation/sample.npz") == fingerprint(sample)
    with pytest.raises(ValueError):
        prepare(primary, primary)
    save_json(output / "language/reader.json", {"template": "different"})
    with pytest.raises(ValueError):
        prepare(primary, output)
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError):
        prepare(primary, tmp_path / "other")
