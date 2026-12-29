"""Offline checks for the Gemma reader. Keep evaluation outcomes out of calibration.

The paired accuracy gate follows reports/preregistration.md. Side preference
and timing are descriptive checks and do not alter any thresholds.
"""

import json
from itertools import pairwise
from math import ceil
from statistics import median

import numpy as np

from locomotion import language, prompts
from locomotion.ant import OBS_NAMES
from locomotion.runtime import read


def decode(reply, length):
    """Independently recover every valid position without shifting bad responses."""
    empty = [0] * length
    if reply.get("finish") != "stop":
        return empty
    try:
        letters = json.loads(reply["text"]).get("choices")
    except (AttributeError, json.JSONDecodeError):
        return empty
    if not isinstance(letters, list) or len(letters) != length:
        return empty
    return [int(letter == "A") - int(letter == "B") for letter in letters]


def verify_panel(folder, description, rows, choices, batch):
    """Regenerate the intended text, including pair order, without opening a server."""
    timings = []
    observed = []
    settings = {"temperature": 0, "seed": 20261229, "num_ctx": 8192, "num_predict": 256}
    for first in range(0, len(rows), batch):
        panel = rows[first : first + batch]
        reply = read(folder / f"{first:02}.json")
        payload = reply["request"]
        text = prompts.reader(description, panel)
        if payload["messages"] != [{"role": "user", "content": text}]:
            raise ValueError(f"Different reader prompt at {folder}/{first}")
        # The study uses one loopback Ollama reader. Catch a changed model,
        # context, thinking mode, or output grammar even if the answer agrees.
        if (
            payload.get("format") != prompts.reader_schema(len(panel))
            or payload.get("model") != "ant-gemma"
            or payload.get("options") != settings
            or payload.get("think") is not False
        ):
            raise ValueError(f"Unexpected reader configuration at {folder}/{first}")
        observed.extend(decode(reply, len(panel)))
        usage = reply["usage"]
        tokens, output = usage["prompt_tokens"], usage["completion_tokens"]
        if not (0 < tokens <= settings["num_ctx"] and 0 <= output <= settings["num_predict"]):
            raise ValueError(f"Check the reader token counts at {folder}/{first}")
        timings.append((reply["seconds"], tokens, output))
    if observed != list(choices):
        raise ValueError(f"Reader predictions differ from raw text at {folder}")
    return timings


def audit_calibration(root, obs):
    """Derive answers directly from the specified field and the sign of the rule."""
    path = root / "language/calibrate"
    calibration = read(path / "calibration.json")
    reader = read(root / "language/reader.json")
    settings = read(path / "inputs.json")
    if (
        reader != calibration["reader"]
        or reader["file"] != "ant-gemma"
        or settings != {"split": "validation", "obs_sha256": language.digest(obs)}
    ):
        raise ValueError("Validation poses or reader differ from the calibration inputs")
    batch = reader["batch_pairs"]
    keys = ("exact", "wrong", "absent")
    predictions = {k: [] for k in keys}
    timings, labels, diagnostics = [], [], []
    expected = language.calibration_panels(obs)
    for i, (trial, replay) in enumerate(zip(calibration["panels"], expected, strict=True)):
        rule, reverse, rows, _ = replay
        field = ("goal_dx", "goal_dy", "hip_1", "vx")[i // 2]
        col = OBS_NAMES.index(field)
        truth = np.sign(np.round(rows[:, 0, col], 5) - np.round(rows[:, 1, col], 5)).astype(int)
        if i % 2:
            truth = -truth
        sign = "smaller" if i % 2 else "larger"
        if (
            rule != f"The response is higher for a {sign} signed {field}."
            or trial["rule"] != rule
            or trial["reversed"] != reverse
            or not np.array_equal(rows, trial["rows"])
            or not np.array_equal(truth, trial["truth"])
            or np.count_nonzero(truth == 1) != 8
            or np.count_nonzero(truth == -1) != 8
        ):
            raise ValueError(f"Calibration labels, sign balance or poses changed in panel {i}")
        labels.extend(truth)
        report = {"field": field, "higher_for": sign}
        for key, desc in zip(keys, (rule, reverse, language.NONE), strict=True):
            timings.extend(verify_panel(path / str(i) / key, desc, rows, trial[key], batch))
            predictions[key].extend(trial[key])
            report[key] = float(np.mean(trial[key] == truth))
        diagnostics.append(report)

    truth = np.array(labels)
    if len(truth) != 128:
        raise ValueError("The synthetic panel must contain all 128 pairs")
    valid = sum(int(np.count_nonzero(p)) for p in predictions.values())
    accuracy = {k: float(np.mean(predictions[k] == truth)) for k in keys}
    passed = (
        accuracy["exact"] >= 0.8
        and accuracy["exact"] >= accuracy["wrong"] + 0.1
        and 0.4 <= accuracy["absent"] <= 0.6
    )
    if calibration["summary"] != {
        "accuracy": accuracy,
        "pairs": len(truth),
        "valid_predictions": valid,
        "complete": True,
        "passed": passed,
    }:
        raise ValueError("Reported calibration does not follow from the observed answers")
    seconds, tokens, generated = zip(*timings, strict=True)
    calls = 2048 * ceil(32 / batch)
    # Keep the real request boundaries, including a possible partial last batch.
    absent = [
        tuple(trial["absent"][i : i + batch])
        for trial in calibration["panels"]
        for i in range(0, 16, batch)
    ]
    return {
        "reversed_equal": int(np.sum(np.equal(predictions["exact"], predictions["wrong"]))),
        "absent_patterns": len(set(absent)),
        "batches_per_condition": len(absent),
        "absent_alternating": sum(
            len(a) > 1 and all(abs(x - y) == 2 for x, y in pairwise(a)) for a in absent
        ),
        "requests": len(timings),
        "batch": batch,
        "panels": diagnostics,
        "accuracy": accuracy,
        "passed": passed,
        "gate_check": True,
        "valid": valid,
        "a_fraction": {k: float(np.mean(np.array(predictions[k]) == 1)) for k in keys},
        "seconds_median": median(seconds),
        "prompt_range": [min(tokens), max(tokens)],
        "output_range": [min(generated), max(generated)],
        "nominal_requests": calls,
        "nominal_hours": calls * median(seconds) / 3600,
    }
