"""Counterexamples for the independent review. No simulator or network required."""

import runpy

import numpy as np
import pytest

checks = runpy.run_path("scripts/verify_evidence_chain.py")


def test_reset_in_another_split_is_not_an_independent_trial():
    with pytest.raises(ValueError, match="duplicate"):
        checks["unique_starts"]([[2, 4], [3, 5], [2, 6]])


def test_frames_are_matched_to_episode_and_time():
    obs = np.arange(120).reshape(60, 2)
    sample = {"start": np.zeros(32), "obs": obs[np.linspace(0, 59, 32).round().astype(int)]}
    checks["verify_frames"](sample, {"obs": obs, "action": obs}, 0)
    sample["obs"][1, 0] += 1
    with pytest.raises(AssertionError):
        checks["verify_frames"](sample, {"obs": obs, "action": obs}, 0)


def test_only_text_line_endings_may_change(tmp_path):
    from hashlib import sha256

    text = tmp_path / "source.json"
    text.write_bytes(b"{}\r\n")
    expected = sha256(b"{}\n").hexdigest()
    checks["verify_pin"](text, expected, normalize=True)
    with pytest.raises(ValueError):
        checks["verify_pin"](text, expected, normalize=False)
    binary = tmp_path / "array.npz"
    binary.write_bytes(text.read_bytes())
    with pytest.raises(ValueError):
        checks["verify_pin"](binary, expected, normalize=True)
