"""Check the evidence shown beside written hypotheses against the actual Qwen prompts."""

import json
from pathlib import Path

import numpy as np
import pytest

from publication.field_examples import examples, order, validate_lines


def test_keep_zero_ties_and_original_order():
    assert order(["0"] * 12) == (1, True)
    assert order(["-2"] * 4 + ["1"] * 4 + ["3"] * 4) == (3, False)
    assert order(["-1"] * 4 + ["0"] * 4 + ["-0"] * 4) == (2, True)
    with pytest.raises(ValueError):
        order(["1"] * 11)


def test_wrong_label_rejected():
    assert validate_lines(["x=0.10000 response=1.2"], ["x"]) == ([["0.10000"]], ["1.2"])
    with pytest.raises(ValueError):
        validate_lines(["y=0.10000 response=1.2"], ["x"])


def test_hill_climber_predictions_and_prompt_reconstruction():
    root = Path("results/transfer/car-ars")
    if not (root / "language/frozen.json").exists():
        pytest.skip("Optional transfer run unavailable")
    data = examples(root)
    assert len(data["items"]) == 32
    item = data["items"][8]
    assert len(item["tree"]) == 12 and data["items"][24]["tree"] is None
    d = json.loads((root / "language/write/0008.json").read_bytes())
    prompt = d["request"]["messages"][0]["content"].splitlines()
    for i, (line, index) in enumerate(zip(prompt[1:-1], item["rows"], strict=True)):
        note = " ".join(f"{n}={v}" for n, v in zip(data["names"], data["obs"][index], strict=True))
        assert note + " response=" + item["response"][i] == line
    assert np.isfinite(item["tree"]).all()
    assert item["prediction"] == json.loads(d["text"])["prediction"].strip()
