"""Check source qualification without fetching or executing a controller."""

import hashlib
import pickle

import numpy as np
import pytest

from transfer.sources import normalizer, verified


def test_normalization_payload_only_reads_saved_observation_statistics():
    """Distractors for rewards and last observation must have no effect."""
    data = {
        "norm_obs": True,
        "obs_rms": {"mean": np.array([3.0, 1.0]), "var": np.array([9.0, 4.0]), "count": 85.0},
        "ret_rms": {"mean": np.array([9.0, 9.0]), "var": np.ones(2)},
        "clip_obs": 10.0,
        "epsilon": 1e-8,
        "old_obs": np.zeros(2),
    }
    raw = pickle.dumps(data, protocol=3)
    settings = normalizer(raw, 2)
    np.testing.assert_equal(settings["mean"], [3.0, 1.0])
    np.testing.assert_equal(settings["variance"], [9.0, 4.0])
    assert settings["clip"] == 10.0 and settings["epsilon"] == 1e-8
    with pytest.raises(ValueError):
        normalizer(raw, 3)


def test_wrong_checksum_does_not_reach_deserialization(tmp_path):
    """The cache is re-checked before every use."""
    path = tmp_path / "weights.zip"
    path.write_bytes(b"upstream")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert verified(path, sha) == b"upstream"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        verified(path, sha)
