"""Local blinded language experiment, separated into resumable H2 phases.

See reports/preregistration.md, H2. Only writer requests contain discovery
responses. The reader predicts A/B labels. Numerical scoring is offline.
"""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

import httpx
import numpy as np

from . import prompts
from .ant import OBS_NAMES
from .runtime import log, read, save_json

WIDTHS = (256,) * 4
NONE = "No description available."


def rng(channel, index=0):
    """Reserve a namespace separate from environment resets and H1 rotations."""
    return np.random.default_rng([20261229, 2002, channel, index])


def examples(values, index):
    """Four observations per rank band. Random ranks break exact ReLU ties."""
    if len(values) < 12:
        raise ValueError("Need at least twelve discovery observations")
    generator = rng(1, index)
    order = np.lexsort((generator.random(len(values)), values))
    middle = len(values) // 2
    chosen = np.r_[order[:4], order[middle - 2 : middle + 2], order[-4:]]
    y = values[chosen]
    return generator.permutation(chosen), bool(y[3] == y[4] or y[7] == y[8])


def pairs(starts):
    """Select 64 different trips without consulting activations, then randomize A/B."""
    gen = rng(2)
    ids = gen.choice(np.unique(starts), 64, replace=False)
    return np.array([gen.choice(np.flatnonzero(starts == i)) for i in ids]).reshape(32, 2)


def sparse_pairs(starts, y, quiet, index):
    """Secondary diagnostic only. Require a different reset for every observation."""
    gen = rng(3, index)
    used = set()

    # Reserve the rare active trips before choosing the more numerous quiet examples.
    def select(mask):
        chosen = []
        for row in gen.permutation(np.flatnonzero(mask)):
            if starts[row] not in used:
                used.add(starts[row])
                chosen.append(row)
            if len(chosen) == 8:
                break
        return chosen

    active, inactive = select(y > quiet), select(y == quiet)
    result = [gen.permutation(pair) for pair in zip(active, inactive)]
    return np.asarray(result, dtype=int).reshape(-1, 2)


def calibration_panels(obs):
    """Balanced synthetic comparisons on validation poses with known signed responses.

    Check both a true description and its reversal, following the sanity checks
    in https://proceedings.mlr.press/v267/oikarinen25a.html .
    """
    gen = rng(4)
    for label in ("goal_dx", "goal_dy", "hip_1", "vx"):
        col = OBS_NAMES.index(label)
        lo, hi = np.quantile(obs[:, col], [0.2, 0.8])
        if round(float(lo), 5) >= round(float(hi), 5):
            raise ValueError(f"Indistinguishable calibration levels for {label}")
        for sign in (1, -1):
            rows = obs[gen.integers(len(obs), size=(16, 2))].copy()
            truth = gen.permutation([1, -1] * 8)
            rows[:, 0, col] = np.where(truth == sign, hi, lo)
            rows[:, 1, col] = np.where(truth == sign, lo, hi)
            rules = [
                f"The response is higher for a {word} signed {label}." for word in ("larger", "smaller")
            ]
            exact, wrong = rules[::sign]
            yield exact, wrong, rows, truth


def calibrated(correct, reversed_rule, absent):
    """Failure of any preregistered gate makes language conclusions inconclusive."""
    return bool(correct >= 0.8 and correct >= reversed_rule + 0.1 and 0.4 <= absent <= 0.6)


def points(expected, choices):
    """A positive sign means A wins. A zero prediction is an invalid response."""
    return np.where(choices == 0, 0.0, np.where(expected == 0, 0.5, expected == choices))


def shuffled(expected, predictions, widths=WIDTHS):
    """Reassign entire description rows within each layer and each basis."""
    gen = rng(5)
    averaged = np.zeros(expected.shape, dtype=float)
    for first in (0, sum(widths)):
        for width in widths:
            group = slice(first, first + width)
            for _ in range(100):
                averaged[group] += points(expected[group], predictions[group][gen.permutation(width)])
            first += width
    return averaged / 100


def intervals(native, rotated):
    """A single bootstrap index matrix preserves all comparisons within each pair."""
    ids = rng(6).integers(len(native), size=(10_000, len(native)))
    output = {}
    for name, effect in (("native", native), ("rotated", rotated), ("difference", native - rotated)):
        ci = np.quantile(effect[ids].mean(axis=1), [0.025, 0.975])
        output[name] = {"gain": float(effect.mean()), "ci95": ci.tolist()}
    return output


def digest(*arrays):
    """Bind the exact order, representation and contents of every input array."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def pin(path, fields):
    """Atomic manifest write on first use, exact comparison on resume."""
    if path.exists():
        if read(path) != fields:
            raise ValueError(f"Frozen language inputs changed at {path}")
    else:
        save_json(path, fields)


def local_url(value):
    """Disable hosted inference, including implicit proxying or redirects."""
    url = urlsplit(value)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Use a local model server on loopback")
    return value.rstrip("/")


def model_info(client, family):
    """Confirm the server model and hash its bytes once per phase."""
    if os.getenv("ANT_BACKEND") == "ollama":
        # Ollama creates a manifest on import. Confirm the underlying GGUF itself.
        # https://docs.ollama.com/import and https://docs.ollama.com/api/show
        name = "ant-" + family
        details = client.post("/api/show", json={"model": name}).raise_for_status().json()
        line = next(s for s in details["modelfile"].splitlines() if s.startswith("FROM "))
        path = Path(line[5:].strip().strip('"'))
        sha = file_sha(path)
        expected = {
            "qwen": "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
            "gemma": "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
        }
        if sha != expected[family]:
            raise ValueError("Imported GGUF differs from the intended study checkpoint")
        version = client.get("/api/version").raise_for_status().json()["version"]
        client.study_model = name
        return {
            "file": name,
            "sha256": sha,
            "build": "ollama-" + version,
            "template": hashlib.sha256(details["template"].encode()).hexdigest(),
        }
    props = client.get("/props").raise_for_status().json()
    path = Path(os.environ.get("LLAMA_MODEL_PATH") or props["model_path"])
    name = Path(props["model_path"]).name
    if path.name != name or family not in name.lower():
        raise ValueError(f"Expected {family}, got {name} with local path {path.name}")
    return {
        "file": name,
        "sha256": file_sha(path),
        "build": props.get("build_info"),
        "template": hashlib.sha256(str(props.get("chat_template")).encode()).hexdigest(),
    }


def complete(client, request):
    """Stream the complete prompt, answer and any reasoning to timestamped logs.

    https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
    https://www.python-httpx.org/quickstart/#streaming-responses
    """
    log("LLM request " + json.dumps(request, ensure_ascii=False))
    start = monotonic()
    text = ""
    finish = None
    usage = {}
    native = "format" in request
    with client.stream(
        "POST", "/api/chat" if native else "/v1/chat/completions", json=request
    ) as response:
        if response.is_error:
            log(response.read().decode(errors="replace"))
            response.raise_for_status()
        for line in response.iter_lines():
            if native and line:
                # https://docs.ollama.com/api/chat streams newline-delimited objects.
                part = json.loads(line)
                if part.get("error"):
                    raise RuntimeError(part["error"])
                token = part.get("message", {}).get("content", "")
                if token:
                    text += token
                    log("LLM chunk " + token)
                if part.get("done"):
                    finish = part.get("done_reason")
                    usage = {
                        "prompt_tokens": part.get("prompt_eval_count"),
                        "completion_tokens": part.get("eval_count"),
                    }
                    break
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            part = json.loads(data)
            if part.get("error"):
                raise RuntimeError(part["error"])
            usage = part.get("usage") or usage
            for choice in part.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning_content"):
                    log("LLM reasoning " + delta["reasoning_content"])
                if delta.get("content"):
                    text += delta["content"]
                    log("LLM chunk " + delta["content"])
                finish = choice.get("finish_reason") or finish
    if not finish:
        raise httpx.ReadError("Stream closed without a final status")
    log(f"LLM reply ({finish}) {text}")
    return {"text": text, "finish": finish, "usage": usage, "seconds": monotonic() - start}


def request_json(client, path, prompt, schema):
    """Cache every raw response, even an invalid one. Retry only transport failures."""
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 20261229,
        "max_tokens": 256,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object", "schema": schema},
    }
    if os.getenv("ANT_BACKEND") == "ollama":
        # https://docs.ollama.com/capabilities/structured-outputs
        payload = {
            "messages": payload["messages"],
            "model": client.study_model,
            "format": schema,
            "stream": True,
            "think": False,
            "keep_alive": "5m",
            "options": {"temperature": 0, "seed": 20261229, "num_ctx": 8192, "num_predict": 256},
        }
    if path.exists():
        result = read(path)
        if result["request"] != payload:
            raise ValueError(f"Cached prompt changed at {path}")
    else:
        for attempt in range(3):
            try:
                result = complete(client, payload)
                break
            except httpx.TransportError as exc:
                log(f"LLM transport failure {path} {exc}")
                if attempt == 2:
                    raise
                sleep(2**attempt)
        save_json(path, {"request": payload, **result})
    try:
        decoded = json.loads(result["text"])
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) and result["finish"] == "stop" else {}


def predict(client, path, description, observations, batch):
    """Partial failures count against coverage and never shift later answers."""
    choices = []
    for first in range(0, len(observations), batch):
        rows = observations[first : first + batch]
        data = request_json(
            client,
            path / f"{first:02}.json",
            prompts.reader(description, rows),
            prompts.reader_schema(len(rows)),
        )
        letters = data.get("choices")
        if not isinstance(letters, list) or len(letters) != len(rows):
            letters = [None] * len(rows)
        choices.extend(1 if item == "A" else -1 if item == "B" else 0 for item in letters)
    return np.asarray(choices, dtype=np.int8)


def progress(root, phase, done, total):
    """Keep local progress separate from the locked accuracy scores."""
    status = {"split": "language", "phase": phase, "done": done, "planned": total}
    save_json(root / "status.json", status)
    if done == total or done % 8 == 0:
        log(f"H2 {phase} {done}/{total}")
    return status


def calibrate(root, client, obs, batch, limit):
    """Validation supplies only physical states. Labels are synthetic signed comparisons."""
    directory = root / "language" / "calibrate"
    pin(directory / "inputs.json", {"split": "validation", "obs_sha256": digest(obs)})
    panels = list(calibration_panels(obs))
    data = []
    for i, (rule, wrong, rows, truth) in enumerate(panels[:limit]):
        trial = {"truth": truth.tolist(), "rule": rule, "reversed": wrong, "rows": rows.tolist()}
        for key, text in (("exact", rule), ("wrong", wrong), ("absent", NONE)):
            trial[key] = predict(client, directory / str(i) / key, text, rows, batch).tolist()
        data.append(trial)
        progress(root, "calibrate", len(data), len(panels))
    acc = {
        key: float(np.mean([points(np.array(t["truth"]), np.array(t[key])) for t in data]))
        for key in ("exact", "wrong", "absent")
    }
    valid = sum(np.count_nonzero(t[k]) for t in data for k in acc)
    result = {
        "accuracy": acc,
        "pairs": sum(len(t["truth"]) for t in data),
        "valid_predictions": int(valid),
        "complete": len(data) == len(panels),
        "passed": len(data) == len(panels) and calibrated(acc["exact"], acc["wrong"], acc["absent"]),
    }
    if result["complete"]:
        pin(
            directory / "calibration.json",
            {
                "summary": result,
                "panels": data,
                "reader": read(directory.parent / "reader.json"),
            },
        )
    log(f"H2 calibration {result}")
    return result


def write(root, client, phase, obs, values, starts, limit):
    """Freeze discovery-only explanations before the held-out panel is accessible."""
    directory = root / "language" / writer_directory(phase)
    inputs = {"data_sha256": digest(obs, values, starts), "targets": values.shape[1]}
    pin(directory / "inputs.json", inputs)
    entries = []
    indices = range(values.shape[1])[:limit]
    planned = len(indices) if phase == "pilot" else values.shape[1]
    for i in indices:
        y = values[:, i]
        rows, ties = examples(y, i)
        answer = request_json(
            client,
            directory / f"{i:04}.json",
            prompts.writer(obs[rows], y[rows]),
            prompts.WRITER_SCHEMA,
        )
        valid = all(isinstance(answer.get(k), str) and answer[k].strip() for k in prompts.FIELDS)
        description = " ".join(answer[k].strip() for k in prompts.FIELDS) if valid else ""
        low = float(y.min())
        fraction = float(np.mean(y > low))
        entries.append(
            {
                "target": i,
                "rows": rows.tolist(),
                "bands_overlap": ties,
                "description": description,
                "minimum": low,
                "constant": fraction == 0,
                "sparse": 0 < fraction <= 0.1,
            }
        )
        status = progress(root, phase, i + 1, planned)
    if phase == "write" and len(entries) == values.shape[1]:
        pin(
            directory.parent / "frozen.json",
            {
                "writer": read(directory / "model.json"),
                "inputs": inputs,
                "entries": entries,
            },
        )
    return {**status, "valid": sum(bool(item["description"]) for item in entries)}


def signed_truth(values, rows):
    """Return +1 for A, −1 for B and zero only for an exact tie."""
    return np.sign(values[rows[:, 0]] - values[rows[:, 1]]).astype(np.int8)


def judge(root, client, batch, frozen, limit):
    """The common panel is fixed independently of activation rank or identity."""
    from .rules import language_data

    directory = root / "language" / "judge"
    obs, values, starts = language_data(root, "test")
    rows = pairs(starts)
    panel = obs[rows]
    pin(
        directory / "inputs.json",
        {
            "test_sha256": digest(obs, values, starts),
            "rows": rows.tolist(),
            "starts": starts[rows].tolist(),
            "frozen_sha256": file_sha(directory.parent / "frozen.json"),
            "reader": read(directory.parent / "reader.json"),
            "calibration_sha256": file_sha(directory.parent / "calibrate" / "calibration.json"),
        },
    )
    # One shared no-description run suffices because the inputs are identical.
    absent = predict(client, directory / "absent", NONE, panel, batch)
    pin(directory / "absent.json", {"choices": absent.tolist()})
    for entry in frozen[:limit]:
        i = entry["target"]
        path = directory / f"{i:04}"
        description = entry["description"]
        choices = (
            predict(client, path, description, panel, batch)
            if description
            else np.zeros(len(rows), dtype=int)
        )
        record = {"target": i, "choices": choices.tolist()}
        # A fixed stratified audit uses one target per layer and basis.
        if i % WIDTHS[0] == 0 and description:
            opposite = f"The response is the negative of the following quantity. {description}"
            record["wrong"] = predict(client, path / "wrong", opposite, panel, batch).tolist()
        if entry["sparse"]:
            rare = sparse_pairs(starts, values[:, i], entry["minimum"], i)
            extra = (
                predict(client, path / "sparse", description, obs[rare], batch)
                if description
                else np.zeros(len(rare), dtype=int)
            )
            record["sparse"] = {
                "rows": rare.tolist(),
                "choices": extra.tolist(),
                "truth": signed_truth(values[:, i], rare).tolist(),
            }
        pin(path / "choices.json", record)
        status = progress(root, "judge", i + 1, len(frozen))
    # The reader never gets the answer key. Missing or invalid responses stay explicit.
    # A limited throughput check cannot unlock held-out accuracy.
    if status["done"] == len(frozen):
        pin(directory / "truth.json", {"labels": signed_truth(values, rows).T.tolist()})
    return status


def score(directory, frozen):
    """Regenerate scores, per-unit records and uncertainty from saved files only."""
    folder = directory / "judge"
    inputs = read(folder / "inputs.json")
    if inputs["frozen_sha256"] != file_sha(directory / "frozen.json"):
        raise ValueError("Frozen descriptions changed")
    if inputs["reader"] != read(directory / "reader.json"):
        raise ValueError("Frozen reader changed")
    if inputs["calibration_sha256"] != file_sha(directory / "calibrate" / "calibration.json"):
        raise ValueError("Frozen calibration changed")
    expected = np.asarray(read(folder / "truth.json")["labels"])
    absent = np.array(read(folder / "absent.json")["choices"])
    if expected.shape != (len(frozen), 32) or absent.shape != (32,):
        raise ValueError("Invalid common panel dimensions")
    predictions = np.zeros_like(expected)
    units = []
    completed = 0
    for entry in frozen:
        i = entry["target"]
        path = folder / f"{i:04}" / "choices.json"
        unit = {"target": i, "complete": path.exists(), "constant": entry["constant"]}
        if path.exists():
            record = read(path)
            if record["target"] != i or np.shape(record["choices"]) != (32,):
                raise ValueError("Mismatched reader output")
            completed += 1
            predictions[i] = record["choices"]
            if "wrong" in record:
                unit["wrong_accuracy"] = points(expected[i], np.array(record["wrong"])).mean()
            if "sparse" in record:
                extra = record["sparse"]
                unit["sparse_n"] = len(extra["choices"])
                if unit["sparse_n"]:
                    unit["sparse_accuracy"] = points(
                        np.array(extra["truth"]), np.array(extra["choices"])
                    ).mean()
        units.append(unit)
    actual = points(expected, predictions)
    baseline = shuffled(expected, predictions, widths=WIDTHS)
    for i, unit in enumerate(units):
        non_ties = expected[i] != 0
        unit.update(
            accuracy=actual[i].mean(),
            shuffled_accuracy=baseline[i].mean(),
            untied_accuracy=actual[i, non_ties].mean() if non_ties.any() else None,
            ties=int((~non_ties).sum()),
            valid=int(np.count_nonzero(predictions[i])),
        )
    save_json(directory / "units.json", {"units": units})
    effects = (actual - baseline).reshape(2, sum(WIDTHS), -1).mean(axis=1)
    summary = intervals(*effects)
    for key, indices in zip(("native", "rotated"), np.split(np.arange(len(frozen)), 2), strict=True):
        mask = expected[indices] != 0
        wrong = [units[i]["wrong_accuracy"] for i in indices if "wrong_accuracy" in units[i]]
        rare = [units[i]["sparse_accuracy"] for i in indices if "sparse_accuracy" in units[i]]
        summary[key].update(
            accuracy=actual[indices].mean(),
            shuffled_accuracy=baseline[indices].mean(),
            untied_accuracy=actual[indices][mask].mean() if mask.any() else None,
            untied_shuffled_accuracy=baseline[indices][mask].mean() if mask.any() else None,
            untied_gain=(actual[indices] - baseline[indices])[mask].mean() if mask.any() else None,
            ties=int((~mask).sum()),
            valid_fraction=(predictions[indices] != 0).mean(),
            no_description_accuracy=points(expected[indices], absent).mean(),
            wrong_n=len(wrong),
            wrong_accuracy=np.mean(wrong) if wrong else None,
            sparse_n=len(rare),
            sparse_accuracy=np.mean(rare) if rare else None,
        )
    calibration = read(directory / "calibrate" / "calibration.json")["summary"]
    complete_pass = completed == len(frozen)
    summary.update(
        completed=completed, total=len(frozen), complete=complete_pass, calibration=calibration
    )
    for key in ("native", "rotated", "difference"):
        summary[key]["conclusion"] = (
            "inconclusive"
            if not (complete_pass and calibration["passed"])
            else "supported"
            if summary[key]["ci95"][0] > 0
            else "no established advantage"
        )
    save_json(directory / "summary.json", summary)
    return summary


def file_sha(path):
    """Hash a local artifact without materializing another copy in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def writer_directory(phase):
    """Keep calibration pilots from different serving engines in separate archives."""
    return "pilot-ollama" if phase == "pilot" and os.getenv("ANT_BACKEND") == "ollama" else phase


def run(root: Path, phase: str, *, limit: int | None = None):
    """Run a local phase or resume its first limit targets. Scoring never calls an LLM."""
    if (limit is not None and limit < 1) or phase not in {
        "pilot",
        "write",
        "calibrate",
        "judge",
        "score",
    }:
        raise ValueError("Expected a valid language phase and positive limit")
    directory = root / "language"
    if phase in {"judge", "score"}:
        frozen = read(directory / "frozen.json")["entries"]
        if [entry["target"] for entry in frozen] != list(range(2 * sum(WIDTHS))):
            raise ValueError("All native and rotated descriptions must be frozen first")
        if phase == "score":
            return score(directory, frozen)
        calibration = read(directory / "calibrate" / "calibration.json")
        if not calibration["summary"]["complete"] or calibration["reader"] != read(
            directory / "reader.json"
        ):
            raise ValueError("The frozen reader must complete calibration before judgment")
    writer = phase in {"pilot", "write"}
    url = local_url(os.getenv("LLAMA_URL", "http://127.0.0.1:8080"))
    batch = int(os.getenv("LLAMA_BATCH", "8"))
    if not 1 <= batch <= 8:
        raise ValueError("LLAMA_BATCH must be between 1 and 8 pairs")
    with httpx.Client(base_url=url, trust_env=False, timeout=300) as client:
        manifest = {
            **model_info(client, "qwen" if writer else "gemma"),
            "batch_pairs": None if writer else batch,
            "prompts_sha256": file_sha(Path(prompts.__file__)),
            "code_sha256": file_sha(Path(__file__)),
        }
        pin(
            directory / writer_directory(phase) / "model.json" if writer else directory / "reader.json",
            manifest,
        )
        if phase == "judge":
            return judge(root, client, batch, frozen, limit)
        if phase == "write":
            from .rules import language_data

            obs, values, starts = language_data(root, "discovery")
        elif phase == "calibrate":
            # Only the engineering smoke test uses pilot frames. The locked split
            # table reserves calibration for validation and never needs activities.
            if not read(root / "validation" / "summary.json")["complete"]:
                raise ValueError("Incomplete validation split")
            with np.load(root / "validation" / "sample.npz") as data:
                return calibrate(root, client, data["obs"], batch, limit)
        else:
            with np.load(root / "pilot" / "sample.npz") as data:
                obs = data["obs"]
                values, starts = data["h"].reshape(len(obs), -1), data["start"]
                limit = 1 if limit is None else limit
        return write(root, client, phase, obs, values, starts, limit)
