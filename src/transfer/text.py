"""Local language-model runs using the Ant serving backend and trial protocol.

A missing client means a strictly offline replay. Every prompt, raw answer,
formatted record and sampled index must already exist and agree.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
from dotenv import load_dotenv

from locomotion import language as lm
from locomotion import prompts as schemas
from locomotion.freeze import fingerprint
from locomotion.runtime import log, read

from . import prompts
from .actor import stream
from .ruleset import panel
from .trials import sample

BATCH = 8


def _check(client, path, value):
    """Output records are immutable. Replays require a pre-existing archive."""
    if client is None and not path.is_file():
        raise FileNotFoundError(path)
    lm.pin(path, value)


def _request(client, path, text, schema, model="gemma"):
    """Read cached outputs with the same decoder used for new inference."""
    if client is None:
        if not path.is_file():
            raise FileNotFoundError(path)
        client = SimpleNamespace(study_model="ant-" + model)
    return lm.request_json(client, path, text, schema)


class Study:
    """Bind the physical vocabulary, widths and strata to one saved controller."""

    def __init__(self, root, key):
        self.root, self.key = root, key
        self.folder = root / "language"
        record = read(root / "rules/summary.json")
        if not record["complete"] or record["key"] != key:
            raise ValueError("Missing or mismatched language task")
        self.widths = record["widths"]
        self.size = 2 * sum(self.widths)
        self.first = set(np.cumsum([0, *(self.widths * 2)[:-1]]))

    def predict(self, client, path, description, observations):
        """One forced choice per pair. Malformed batches get zero credit."""
        choices = []
        for i in range(0, len(observations), BATCH):
            rows = observations[i : i + BATCH]
            msg = prompts.reader(self.key, description, rows)
            data = _request(client, path / f"{i:02d}.json", msg, schemas.reader_schema(len(rows)))
            letters = data.get("choices")
            if not isinstance(letters, list) or len(letters) != len(rows):
                letters = [None] * len(rows)
            choices.extend(1 if x == "A" else -1 if x == "B" else 0 for x in letters)
        return choices

    def write(self, client, limit):
        """Construct native and rotated descriptions only from discovery observations."""
        d = sample(self.root, "discovery")
        obs, y = d["obs"], panel(self.root, self.key, d)
        folder = self.folder / "write"
        inputs = {"targets": self.size, "data_sha256": lm.digest(obs, y, d["start"])}
        _check(client, folder / "inputs.json", inputs)
        entries = []
        for i in range(self.size)[:limit]:
            values = y[:, i]
            rows, ties = lm.examples(values, stream(self.key, "discovery", i, 501))
            answer = _request(
                client,
                folder / f"{i:04d}.json",
                prompts.writer(self.key, obs[rows], values[rows]),
                schemas.WRITER_SCHEMA,
                "qwen",
            )
            valid = all(isinstance(answer.get(k), str) and answer[k].strip() for k in schemas.FIELDS)
            text = " ".join(answer[k].strip() for k in schemas.FIELDS) if valid else ""
            minimum = float(values.min())
            fraction = float(np.mean(values > minimum))
            entries.append(
                {
                    "target": i,
                    "rows": rows.tolist(),
                    "bands_overlap": ties,
                    "description": text,
                    "minimum": minimum,
                    "constant": fraction == 0,
                    "sparse": 0 < fraction <= 0.1,
                }
            )
            if client is not None:
                lm.progress(self.root, "write", i + 1, self.size)
        if len(entries) == self.size:
            _check(
                client,
                self.folder / "frozen.json",
                {"writer": read(folder / "model.json"), "inputs": inputs, "entries": entries},
            )
        return len(entries)

    def calibrate(self, client):
        """Require complete discovery text before the first validation prompt."""
        if len(read(self.folder / "frozen.json")["entries"]) != self.size:
            raise ValueError("Incomplete discovery inventory")
        obs = sample(self.root, "validation")["obs"]
        folder = self.folder / "calibrate"
        _check(client, folder / "inputs.json", {"split": "validation", "obs_sha256": lm.digest(obs)})
        panels = list(prompts.calibration(self.key, obs))
        data = []
        for i, (rule, wrong, rows, truth) in enumerate(panels):
            trial = {"rule": rule, "reversed": wrong, "truth": truth.tolist(), "rows": rows.tolist()}
            for label, text in (("exact", rule), ("wrong", wrong), ("absent", lm.NONE)):
                trial[label] = self.predict(client, folder / str(i) / label, text, rows)
            data.append(trial)
            if client is not None:
                lm.progress(self.root, "calibrate", i + 1, len(panels))
        truth = np.concatenate([t["truth"] for t in data])
        preds = {k: np.concatenate([t[k] for t in data]) for k in ("exact", "wrong", "absent")}
        acc = {k: float(lm.points(truth, v).mean()) for k, v in preds.items()}
        result = {
            "complete": len(truth) == 128,
            "pairs": len(truth),
            "accuracy": acc,
            "valid_predictions": sum(int(np.count_nonzero(v)) for v in preds.values()),
            "passed": lm.calibrated(acc["exact"], acc["wrong"], acc["absent"]),
        }
        _check(
            client,
            folder / "calibration.json",
            {"summary": result, "panels": data, "reader": read(self.folder / "reader.json")},
        )
        if client is not None:
            log(f"{self.key} validation reader {result}")
        return result

    def judge(self, client, limit):
        """Run the same paired observations for every target. Save truth only after completion."""
        d = sample(self.root, "test")
        obs, starts = d["obs"], d["start"]
        values = panel(self.root, self.key, d)
        frozen = read(self.folder / "frozen.json")["entries"]
        if [r["target"] for r in frozen] != list(range(self.size)):
            raise ValueError("Missing frozen descriptions")
        folder = self.folder / "judge"
        # Common random numbers across tasks by design. Actual trials use independent resets.
        rows = lm.pairs(starts)
        if len(np.unique(starts[rows])) != 64:
            raise ValueError("A held-out trip was reused")
        _check(
            client,
            folder / "inputs.json",
            {
                "test_sha256": lm.digest(obs, values, starts),
                "rows": rows.tolist(),
                "starts": starts[rows].tolist(),
                "frozen_sha256": fingerprint(self.folder / "frozen.json"),
                "reader": read(self.folder / "reader.json"),
                "calibration_sha256": fingerprint(self.folder / "calibrate/calibration.json"),
            },
        )
        absent = self.predict(client, folder / "absent", lm.NONE, obs[rows])
        _check(client, folder / "absent.json", {"choices": absent})
        for item in frozen[:limit]:
            i, text = item["target"], item["description"]
            path = folder / f"{i:04d}"
            pred = self.predict(client, path, text, obs[rows]) if text else [0] * len(rows)
            record = {"target": i, "choices": pred}
            if i in self.first and text:
                reverse = f"The response is the negative of the following quantity. {text}"
                record["wrong"] = self.predict(client, path / "wrong", reverse, obs[rows])
            if item["sparse"]:
                extra = lm.sparse_pairs(
                    starts, values[:, i], item["minimum"], stream(self.key, "test", i, 503)
                )
                record["sparse"] = {
                    "rows": extra.tolist(),
                    "choices": self.predict(client, path / "sparse", text, obs[extra])
                    if text
                    else [0] * len(extra),
                    "truth": lm.signed_truth(values[:, i], extra).tolist(),
                }
            _check(client, path / "choices.json", record)
            if client is not None:
                lm.progress(self.root, "judge", i + 1, self.size)
        if len(frozen[:limit]) == self.size:
            _check(client, folder / "truth.json", {"labels": lm.signed_truth(values, rows).T.tolist()})
        return len(frozen[:limit])


def run(root, key, phase, limit):
    """Keep local inference and offline checking in independent CLI phases."""
    load_dotenv(".env")
    if os.getenv("ANT_BACKEND") != "ollama" or int(os.getenv("LLAMA_BATCH", "8")) != BATCH:
        raise ValueError("Use the registered Ollama backend and eight pairs per request")
    if limit is not None and (limit < 1 or phase not in ("write", "judge")):
        raise ValueError("A positive limit is available for write and judge only")
    study = Study(root, key)
    if phase in ("judge", "score"):
        from .lock import verify

        verify(root)
    if phase == "score":
        from .text_scores import score

        return score(study)
    writer = phase == "write"
    url = lm.local_url(os.environ["LLAMA_URL"])
    with httpx.Client(base_url=url, trust_env=False, timeout=300) as client:
        identity = {
            **lm.model_info(client, "qwen" if writer else "gemma"),
            "batch_pairs": None if writer else BATCH,
            "prompts_sha256": fingerprint(Path(prompts.__file__)),
            "code_sha256": fingerprint(Path(__file__)),
            "key": key,
        }
        lm.pin(study.folder / ("write/model.json" if writer else "reader.json"), identity)
        if writer:
            return study.write(client, limit)
        if phase == "calibrate":
            return study.calibrate(client)
        if phase == "judge":
            return study.judge(client, limit)
        raise ValueError("Unknown inference stage")
