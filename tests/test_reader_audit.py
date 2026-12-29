"""Synthetic tests of reader verification. No language model runs here."""

import json

import numpy as np
import pytest

from locomotion import language, prompts
from locomotion.runtime import save_json
from publication.reader_audit import audit_calibration, decode, verify_panel


def prediction(prompt, choices):
    """Match the persisted Ollama record including its reported token counts."""
    return {
        "request": {
            "messages": [{"role": "user", "content": prompt}],
            "format": prompts.reader_schema(len(choices)),
            "model": "ant-gemma",
            "options": {"temperature": 0, "seed": 20261229, "num_ctx": 8192, "num_predict": 256},
            "think": False,
        },
        "text": json.dumps({"choices": choices}),
        "finish": "stop",
        "usage": {"prompt_tokens": 5200, "completion_tokens": 17},
        "seconds": 2.0,
    }


def test_invalid_answers_retain_every_slot():
    reply = prediction("body", ["B", "A", "C"])
    assert decode(reply, 3) == [-1, 1, 0]
    assert decode(reply, 2) == [0, 0]
    assert decode({**reply, "finish": "length"}, 3) == [0, 0, 0]
    assert decode({**reply, "text": "not JSON"}, 3) == [0, 0, 0]


def test_prompt_reconstruction_rejects_leaked_labels_and_wrong_batch_size(tmp_path):
    pairs = np.zeros((2, 2, 29))
    prompt = prompts.reader("rule", pairs)
    path = tmp_path / "00.json"
    save_json(path, prediction(prompt, ["A", "B"]))
    args = (tmp_path, "rule", pairs, [1, -1], 8)
    assert len(verify_panel(*args)) == 1
    save_json(path, prediction(prompt + " expected A", ["A", "B"]))
    with pytest.raises(ValueError):
        verify_panel(*args)
    save_json(path, prediction(prompt, ["A"]))
    with pytest.raises(ValueError):
        verify_panel(*args)


def fake_run(root):
    """Populate known exact, reversed and balanced absent-description controls."""
    obs = np.random.default_rng(907).normal(size=(180, 29))
    directory = root / "language/calibrate"
    panels = []
    reader = {"file": "ant-gemma", "batch_pairs": 8}
    save_json(root / "language/reader.json", reader)
    save_json(directory / "inputs.json", {"split": "validation", "obs_sha256": language.digest(obs)})
    for i, (rule, wrong, rows, truth) in enumerate(language.calibration_panels(obs)):
        panel = {"rule": rule, "reversed": wrong, "truth": truth.tolist(), "rows": rows.tolist()}
        for name, description, sign in (
            ("exact", rule, truth),
            ("wrong", wrong, -truth),
            ("absent", language.NONE, np.ones(16, dtype=int)),
        ):
            panel[name] = sign.tolist()
            for j in (0, 8):
                prompt = prompts.reader(description, rows[j : j + 8])
                choices = ["A" if val == 1 else "B" for val in sign[j : j + 8]]
                save_json(directory / str(i) / name / f"{j:02d}.json", prediction(prompt, choices))
        panels.append(panel)
    summary = {
        "accuracy": {"exact": 1.0, "wrong": 0.0, "absent": 0.5},
        "pairs": 128,
        "valid_predictions": 384,
        "complete": True,
        "passed": True,
    }
    save_json(directory / "calibration.json", {"reader": reader, "panels": panels, "summary": summary})
    return obs


def test_rebuilds_all_raw_pairs_from_validation_only(tmp_path):
    obs = fake_run(tmp_path)
    result = audit_calibration(tmp_path, obs)
    assert result["requests"] == 48
    assert result["a_fraction"]["absent"] == 1.0
    assert result["nominal_hours"] == pytest.approx(8192 * 2 / 3600)
    assert result["gate_check"] is True
    assert result["reversed_equal"] == 0 and result["absent_patterns"] == 1
    assert result["absent_alternating"] == 0
    assert result["batches_per_condition"] == 16
    obs[0, 0] += 5
    with pytest.raises(ValueError):
        audit_calibration(tmp_path, obs)


def test_refuse_tampering_with_control_choices(tmp_path):
    obs = fake_run(tmp_path)
    file = tmp_path / "language/calibrate/0/absent/00.json"
    record = json.loads(file.read_text())
    record["text"] = json.dumps({"choices": ["B"] * 8})
    save_json(file, record)
    with pytest.raises(ValueError):
        audit_calibration(tmp_path, obs)
