"""Freeze the protocol inputs before the first held-out trial."""

import hashlib
import json
import os
from pathlib import Path

from .runtime import COUNT, read, save_json, seed


def fingerprint(file):
    """Keep the original byte-level comparisons for code and binary arrays."""
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json(file):
    """Match the repository's LF checkout *before* taking any byte-level pins.

    The inference workers are already fixed. On Windows their JSON may use CRLF,
    while Git and the Hub archive use LF. Escaped sequences in strings are kept.
    https://git-scm.com/docs/gitattributes#_end_of_line_conversion
    """
    if file.suffix != ".json":
        raise ValueError(f"Only JSON may undergo end-of-line normalization: {file}")
    raw = file.read_bytes()
    standardized = raw.replace(b"\r\n", b"\n")
    if raw != standardized:
        if json.loads(raw) != json.loads(standardized):
            raise ValueError(f"JSON content changed at {file}")
        temporary = file.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(standardized)
        temporary.replace(file)


def validate_language(directory, expected):
    """Match every frozen description to its raw answer, including failed writes."""
    frozen = read(directory / "frozen.json")
    entries = frozen["entries"]
    if [row["target"] for row in entries] != list(range(expected)):
        raise ValueError("Unexpected writer target order or missing targets")
    writer = directory / "write"
    if (
        frozen["writer"] != read(writer / "model.json")
        or frozen["inputs"] != read(writer / "inputs.json")
        or frozen["inputs"]["targets"] != expected
    ):
        raise ValueError("Different writer or discovery inputs")
    calibration = read(directory / "calibrate/calibration.json")
    if calibration["reader"] != read(directory / "reader.json"):
        raise ValueError("The calibrated reader changed")
    if not calibration["summary"]["complete"] or calibration["summary"]["pairs"] != 128:
        raise ValueError("Incomplete reader calibration")
    fields = ("rule", "exceptions", "prediction")
    for i, row in enumerate(entries):
        reply = read(writer / f"{i:04d}.json")
        try:
            answer = json.loads(reply["text"]) if reply["finish"] == "stop" else {}
        except json.JSONDecodeError:
            answer = {}
        valid = isinstance(answer, dict) and all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in fields
        )
        text = " ".join(answer[k].strip() for k in fields) if valid else ""
        if row["description"] != text:
            raise ValueError(f"Frozen description differs from raw answer for target {i}")


def _raw_digests(root):
    """Pin ordered prompts and responses without platform-specific line endings."""
    result = {}
    for phase in ("write", "calibrate"):
        folder = root / "language" / phase
        digest = hashlib.sha256()
        for path in sorted(folder.rglob("*.json"), key=lambda p: p.as_posix()):
            digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
        result[phase] = digest.hexdigest()
    return result


def manifest(root, prepare=False):
    """Bind the frozen rules, candidate list, language models, templates and all split IDs."""
    fixed = [
        "pilot/summary.json",
        "discovery/sample.npz",
        "validation/sample.npz",
        "rules/stats.npz",
        "steering/discovery/summary.json",
        "language/frozen.json",
        "language/reader.json",
        "language/calibrate/calibration.json",
        *(f"rules/layer-{i}.json" for i in range(4)),
    ]
    for phase in ("pilot", "discovery", "validation", "steering/discovery"):
        if not read(root / phase / "summary.json")["complete"]:
            raise ValueError(f"{phase} is incomplete")
    validate_language(root / "language", 2048)
    for role in ("write/model", "reader"):
        model = read(root / "language" / f"{role}.json")
        for name, key in (("language", "code_sha256"), ("prompts", "prompts_sha256")):
            if model[key] != fingerprint(Path("src/locomotion") / f"{name}.py"):
                raise ValueError(f"{role} used a different {name} implementation")
    for phase in ("discovery", "validation"):
        if read(root / phase / "summary.json")["sample_digest"] != fingerprint(
            root / phase / "sample.npz"
        ):
            raise ValueError(f"{phase} sample digest mismatch")
        fixed.append(f"{phase}/summary.json")
    if prepare:
        for name in fixed:
            if name.endswith(".json"):
                canonical_json(root / name)
    files = [root / p for p in fixed] + sorted(Path("src/locomotion").glob("*.py"))
    files.extend([Path("run.py"), Path("reports/preregistration.md"), Path("uv.lock")])
    return {
        "sha256": {f.as_posix(): fingerprint(f) for f in files},
        "language_evidence": _raw_digests(root),
        "streams": {s: [[seed(s, i, j) for j in range(3)] for i in range(n)] for s, n in COUNT.items()},
    }


def freeze(root, create=False):
    """Refuse to silently change a discovery build after seeing test outcomes."""
    path = root / "freeze.json"
    if not path.exists() and not create:
        raise ValueError("Run freeze and archive the manifest before opening test episodes")
    if not path.exists() and ((root / "test").exists() or (root / "steering/test").exists()):
        raise ValueError("Test outputs predate the discovery manifest")
    current = manifest(root, prepare=not path.exists())
    if path.exists():
        if read(path) != current:
            raise ValueError("Frozen experiment changed. Record an explicit protocol amendment.")
    else:
        save_json(path, current)
        canonical_json(path)
