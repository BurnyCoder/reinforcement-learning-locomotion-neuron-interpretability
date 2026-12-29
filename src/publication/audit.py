"""Offline pre-test checks. Only pilot, discovery and validation outcomes are read."""

import hashlib
import json

import numpy as np

from locomotion import language, prompts, rules, steering
from locomotion.runtime import COUNT, read, seed

TOKENIZER_SHA = "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2"


def unique_resets():
    """Compare actual seed integers, not merely split labels or stream names."""
    groups = {name: [seed(name, i) for i in range(n)] for name, n in COUNT.items()}
    for phase in ("pilot", "test"):
        stream, count = steering.PHASES[phase]
        groups[f"paired_{phase}"] = [
            int(np.random.SeedSequence([steering.MASTER, stream, i]).spawn(5)[0].generate_state(1)[0])
            for i in range(count)
        ]
    flat = [value for entries in groups.values() for value in entries]
    if len(flat) != len(set(flat)):
        raise ValueError("Body reset collision across split or branch families")
    return {name: len(vals) for name, vals in groups.items()}


def check_writer(obs, values, i, reply, frozen):
    """Regenerate the request and all activity labels from discovery rows."""
    ids, overlap = language.examples(values, i)
    request = reply["request"]
    if (
        request["messages"] != [{"role": "user", "content": prompts.writer(obs[ids], values[ids])}]
        or request["model"] != "ant-qwen"
        or request["format"] != prompts.WRITER_SCHEMA
    ):
        raise ValueError(f"Different writer prompt for target {i}")
    floor = float(values.min())
    rate = float(np.mean(values > floor))
    expected = {
        "target": i,
        "rows": ids.tolist(),
        "bands_overlap": bool(overlap),
        "minimum": floor,
        "constant": rate == 0,
        "sparse": 0 < rate <= 0.1,
    }
    if frozen is not None:
        for key, value in expected.items():
            if frozen[key] != value:
                raise ValueError(f"Changed {key} for target {i}")
    return expected


def context_probe(path, observations, descriptions):
    """Estimate the text budget independently of the local GGUF serving engine.

    This uses Google's separately distributed Hugging Face tokenizer, without a
    chat template. Actual Ollama usage and finish status are checked separately.
    https://huggingface.co/google/gemma-4-E2B-it/blob/4adf15748de9e1a0097b6274cee9c15836c41c37/tokenizer.json
    """
    import tokenizers

    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected reader tokenizer")
    tokenizer = tokenizers.Tokenizer.from_file(str(path))

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    lengths = [
        length(prompts.reader(rule, rows[first : first + 8]))
        for rule, _, rows, _ in language.calibration_panels(observations)
        for first in (0, 8)
    ]
    longest = max(descriptions, key=length, default="")
    longest_obs = max(observations, key=lambda x: length(prompts.observation(x)))
    probe = prompts.reader(
        "The response is the negative of the following quantity. " + longest,
        np.tile(longest_obs, (8, 2, 1)),
    )
    return {
        "tokenizer_sha256": TOKENIZER_SHA,
        "tokenizers": tokenizers.__version__,
        "min_calibration": min(lengths),
        "max_calibration": max(lengths),
        "longest_description": length(longest),
        "eight_pair_stress_prompt": length(probe),
        "chat_format_included": False,
        "context": 8192,
        "generation_budget": 256,
    }


def discovery_check(root, tokenizer_path=None, limit=None):
    """Bind the writer corpus to the actor's sampled observations and rotation."""
    folder = root / "language"
    frozen = read(folder / "frozen.json")["entries"] if (folder / "frozen.json").exists() else None
    obs, y, starts = rules.language_data(root, "discovery")
    if language.digest(obs, y, starts) != read(folder / "write/inputs.json")["data_sha256"]:
        raise ValueError("Discovery activation or observation mismatch")
    paths = sorted((folder / "write").glob("[0-9][0-9][0-9][0-9].json"))[:limit]
    if (
        not paths
        or [int(p.stem) for p in paths] != list(range(len(paths)))
        or (frozen and limit is None and len(paths) != y.shape[1])
    ):
        raise ValueError("Writer records must be a complete prefix")
    metadata, descriptions, lengths = [], [], []
    for i, path in enumerate(paths):
        reply = read(path)
        metadata.append(check_writer(obs, y[:, i], i, reply, frozen[i] if frozen else None))
        lengths.append(reply["usage"]["prompt_tokens"])
        try:
            answer = json.loads(reply["text"]) if reply["finish"] == "stop" else {}
        except json.JSONDecodeError:
            continue
        if isinstance(answer, dict) and all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in prompts.FIELDS
        ):
            descriptions.append(" ".join(answer[k].strip() for k in prompts.FIELDS))
    results = {
        "reset_groups": unique_resets(),
        "discovery_frames": len(obs),
        "writer_records": len(paths),
        "inputs_reproduced": True,
        "descriptions_frozen": frozen is not None,
        "writer_prompt_tokens": [min(lengths), max(lengths)],
        "valid": len(descriptions),
        "over_word_budget": sum(len(d.split()) > 60 for d in descriptions),
        "word_range": [
            min((len(d.split()) for d in descriptions), default=None),
            max((len(d.split()) for d in descriptions), default=None),
        ],
    }
    for key in ("constant", "sparse", "bands_overlap"):
        results[key] = sum(row[key] for row in metadata)
    if tokenizer_path:
        validation = rules.sample(root, "validation")
        results["reader_probe"] = context_probe(tokenizer_path, validation["obs"], descriptions)
    return results
