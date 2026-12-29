"""Synthetic controls for H2. No model or external server is required."""

import json
import sys
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from locomotion import language as lang, prompts


def test_ollama_local_chat(monkeypatch, tmp_path):
    """Keep local inference schema-constrained and record the real completion counts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANT_BACKEND", "ollama")

    def serve(request):
        body = json.loads(request.content)
        assert request.url.path == "/api/chat" and body["model"] == "ant-qwen"
        assert body["think"] is False and body["options"]["num_ctx"] == 8192
        assert body["format"] == prompts.reader_schema(1)
        lines = [
            {"message": {"content": '{"choices":["B"]}'}},
            {"done": True, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 7},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, lines)))

    with httpx.Client(transport=httpx.MockTransport(serve), base_url="http://127.0.0.1") as client:
        client.study_model = "ant-qwen"
        assert lang.predict(client, tmp_path, "example", np.zeros((1, 2, 29)), 1).tolist() == [-1]
    assert lang.read(tmp_path / "00.json")["usage"]["completion_tokens"] == 7


def test_examples_preserve_tied_units_without_duplicate_rows():
    """Sampling must remain reproducible when every activation ties."""
    data = np.zeros(80)
    sample, ties = lang.examples(data, 7)
    assert ties and len(np.unique(sample)) == 12
    np.testing.assert_array_equal(sample, lang.examples(data, 7)[0])
    assert not np.array_equal(sample, lang.examples(data, 8)[0])
    data = np.arange(80)
    sample, ties = lang.examples(data, 7)
    assert not ties and set(sample) == set([*range(4), *range(38, 42), *range(76, 80)])


def test_blinded_pairs_and_sparse_coverage():
    """Pairs use distinct starts. The diagnostic has a separate selection rule."""
    starts = np.repeat(np.arange(70), 4)
    rows = lang.pairs(starts)
    assert rows.shape == (32, 2) and len(np.unique(starts[rows])) == 64
    np.testing.assert_array_equal(rows, lang.pairs(starts))
    with pytest.raises(ValueError):
        lang.pairs(starts[:100])
    values = np.zeros(len(starts))
    values[::36] = 4
    rare = lang.sparse_pairs(starts, values, 0, 3)
    assert np.all(np.abs(np.diff(values[rare], axis=1)) == 4)
    assert len(rare) == 8 and len(np.unique(starts[rare])) == 16
    assert len(lang.sparse_pairs(starts, np.zeros_like(values), 0, 3)) == 0


def test_calibration_balanced_and_blinded():
    """Ground truth comes from a selected physical component, never an LLM."""
    x = np.random.default_rng(42).normal(size=(256, 29))
    panels = list(lang.calibration_panels(x))
    assert sum(len(pair) for _, _, pair, _ in panels) == 128
    for rule, wrong, pair, expected in panels:
        assert np.sum(expected) == 0 and rule != wrong
        # Verify the sign implied by the prose, not only the class balance.
        index = prompts.OBS_NAMES.index(rule.split()[-1].rstrip("."))
        signed = np.sign(pair[:, 0, index] - pair[:, 1, index])
        np.testing.assert_array_equal(expected, signed if "larger" in rule else -signed)
        question = prompts.reader(rule, pair[:2])
        assert rule in question and wrong not in question
        assert "unit_id" not in question and "answer_key" not in question
    assert lang.calibrated(0.8, 0.7, 0.4)
    assert not lang.calibrated(0.9, 0.85, 0.5)
    assert not lang.calibrated(1.0, 0.1, 0.7)


def test_failures_ties_shuffles_and_pair_bootstrap():
    """Invalid answers lose even on ties. Both bases share the same pair blocks."""
    expected = np.array([[1, -1, 0, 0], [-1, 1, 0, 0]])
    choices = np.array([[1, 1, 1, 0], [-1, 1, -1, 1]])
    scores = lang.points(expected, choices)
    np.testing.assert_array_equal(scores, [[1, 0, 0.5, 0], [1, 1, 0.5, 0.5]])
    predictions = np.tile(expected, (4, 1))
    means = lang.shuffled(predictions, predictions, widths=(2, 2))
    assert means.shape == predictions.shape and np.all(means[:, :2] < 1)
    blocks = np.array([0.60, 0.12, -0.5, 0.3])
    result = lang.intervals(blocks, blocks)
    assert result["difference"]["ci95"] == [0.0, 0.0]
    assert result["native"]["gain"] == pytest.approx(blocks.mean())


def test_manifest_rejects_drift_and_remote_server(tmp_path):
    """Resume must never silently change prompts, inputs or evaluator."""
    path = tmp_path / "manifest.json"
    lang.pin(path, {"model": "same"})
    lang.pin(path, {"model": "same"})
    with pytest.raises(ValueError, match="changed"):
        lang.pin(path, {"model": "different"})
    with pytest.raises(ValueError, match="local"):
        lang.local_url("https://example.com")


def test_partial_writer_never_exposes_test_data(tmp_path):
    """A missing writer lock blocks judgment before the test split is read."""
    with pytest.raises(FileNotFoundError):
        lang.run(tmp_path, "judge", limit=1)
    assert not (tmp_path / "language" / "judge").exists()


def test_stream_and_invalid_answer_cache(tmp_path, monkeypatch):
    """Reassemble SSE chunks, respect finish status and never retry a short answer."""
    messages = []
    monkeypatch.setattr(lang, "log", messages.append)
    calls = []

    def serve(request):
        calls.append(request)
        parts = [
            {"choices": [{"delta": {"content": '{"choices":'}}]},
            {"choices": [{"delta": {"content": '["A"]}'}, "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 4}},
        ]
        stream = "".join(f"data: {json.dumps(part)}\n\n" for part in parts) + "data: [DONE]\n\n"
        return httpx.Response(200, text=stream)

    with httpx.Client(transport=httpx.MockTransport(serve), base_url="http://localhost") as client:
        for _ in range(2):
            prediction = lang.predict(client, tmp_path, "same", np.zeros((1, 2, 29)), 1)
            assert prediction.tolist() == [0]
    cached = lang.read(tmp_path / "00.json")
    assert len(calls) == 1 and cached["usage"]["completion_tokens"] == 4
    assert any('{"choices":["A"]}' in line for line in messages)


def test_offline_pilot_resumes(tmp_path, monkeypatch):
    """Exercise writing and cache reuse with a synthetic local response."""
    path = tmp_path / "pilot"
    path.mkdir()
    rng = np.random.default_rng(22)
    np.savez(
        path / "sample.npz",
        obs=rng.normal(size=(64, 29)),
        h=rng.normal(size=(64, 4, 256)),
        start=np.arange(64),
    )
    monkeypatch.setattr(lang, "model_info", lambda *_: {"file": "Qwen", "sha256": "abc"})
    seen = []

    def fake(*args):
        seen.append(args)
        return {
            "text": json.dumps({"rule": "right", "exceptions": "none", "prediction": "higher"}),
            "finish": "stop",
            "usage": {},
        }

    monkeypatch.setattr(lang, "complete", fake)
    lang.run(tmp_path, "pilot", limit=1)
    lang.run(tmp_path, "pilot", limit=1)
    assert len(seen) == 1
    assert not (tmp_path / "language" / "frozen.json").exists()


def test_paired_protocol_end_to_end(tmp_path, monkeypatch):
    """Run tiny synthetic phases, fail calibration and reproduce scores without a server."""
    data = np.random.default_rng(42)
    obs = data.normal(size=(128, 29))
    values = data.normal(size=(128, 4))
    values[:, 0] = 0  # Ensure tied targets stay visible.
    (tmp_path / "validation").mkdir()
    np.savez(tmp_path / "validation" / "sample.npz", obs=data.normal(size=(128, 29)))
    lang.save_json(tmp_path / "validation" / "summary.json", {"complete": True})
    accesses = []

    def samples(root, split):
        accesses.append(split)
        sl = slice(64) if split == "discovery" else slice(64, 128)
        return obs[sl], values[sl], np.arange(128)[sl]

    def fake(client, request):
        schema = request["response_format"]["schema"]["properties"]
        if "choices" in schema:
            assert "response=" not in request["messages"][0]["content"]
            answer = {"choices": ["A"] * schema["choices"]["maxItems"]}
        else:
            answer = dict.fromkeys(prompts.FIELDS, "unknown")
        return {"text": json.dumps(answer), "finish": "stop"}

    monkeypatch.setitem(sys.modules, "locomotion.rules", SimpleNamespace(language_data=samples))
    monkeypatch.setattr(lang, "WIDTHS", (2,))
    monkeypatch.setattr(lang, "log", lambda *_: None)
    monkeypatch.setattr(lang, "model_info", lambda _, family: {"file": family})
    monkeypatch.setattr(lang, "complete", fake)
    lang.run(tmp_path, "write")
    assert accesses == ["discovery"]
    assert not lang.run(tmp_path, "calibrate")["passed"]
    lang.run(tmp_path, "judge", limit=1)
    assert not (tmp_path / "language" / "judge" / "truth.json").exists()
    with pytest.raises(FileNotFoundError):
        lang.run(tmp_path, "score")
    lang.run(tmp_path, "judge")
    assert accesses == ["discovery", "test", "test"]
    monkeypatch.setattr(lang, "complete", lambda *_: pytest.fail("Scoring contacted the server"))
    report = lang.run(tmp_path, "score")
    assert report["complete"] and report["total"] == 4
    assert report["native"]["ties"] == 32
    assert report["native"]["conclusion"] == "inconclusive"
    assert report["rotated"]["gain"] == pytest.approx(0.0)
    assert report["rotated"]["untied_gain"] == pytest.approx(0.0)
    lang.save_json(tmp_path / "language" / "reader.json", {"file": "changed"})
    with pytest.raises(ValueError, match="reader"):
        lang.run(tmp_path, "score")
