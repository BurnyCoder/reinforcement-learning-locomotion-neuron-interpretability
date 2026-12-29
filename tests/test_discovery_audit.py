"""Check that the independent discovery audit catches changed examples and headers."""

import numpy as np
import pytest

from locomotion import language, prompts
from publication.audit import check_writer, unique_resets


def test_disjoint_preregistered_bootstrap_units():
    """Discovery pairs intentionally reuse original discovery resets only."""
    groups = unique_resets()
    assert groups["paired_test"] == 128
    assert groups["test"] == 256
    assert groups["circuit"] == 256


def test_undisclosed_outcome_in_writer_prompt_is_detected():
    """An extra field or a changed response value invalidates the record."""
    obs = np.zeros((24, 29))
    y = np.arange(24, dtype=np.float32)
    rows, _ = language.examples(y, 4)
    request = {
        "messages": [{"role": "user", "content": prompts.writer(obs[rows], y[rows])}],
        "format": prompts.WRITER_SCHEMA,
        "model": "ant-qwen",
    }
    reply = {
        "request": request,
        "text": "{}",
        "finish": "stop",
        "usage": {"prompt_tokens": 4000, "completion_tokens": 12},
    }
    result = check_writer(obs, y, 4, reply, None)
    assert not result["constant"]
    request["messages"][0]["content"] += " this trip reached its goal"
    with pytest.raises(ValueError, match="prompt"):
        check_writer(obs, y, 4, reply, None)


def test_constant_units_cannot_be_relabeled_sparse():
    """Keep placeholders distinct from rare varying coordinates."""
    obs = np.zeros((24, 29))
    y = np.zeros(24)
    rows, _ = language.examples(y, 9)
    request = {
        "messages": [{"role": "user", "content": prompts.writer(obs[rows], y[rows])}],
        "format": prompts.WRITER_SCHEMA,
        "model": "ant-qwen",
    }
    reply = {"request": request, "usage": {"prompt_tokens": 4010, "completion_tokens": 20}}
    metadata = {
        "target": 9,
        "rows": rows.tolist(),
        "bands_overlap": True,
        "constant": True,
        "sparse": True,
        "minimum": 0.0,
    }
    with pytest.raises(ValueError, match="sparse"):
        check_writer(obs, y, 9, reply, metadata)
