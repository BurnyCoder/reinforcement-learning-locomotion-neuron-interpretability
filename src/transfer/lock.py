"""Freeze a transfer controller before any held-out trial.

JSON hashes cover the same bytes across Windows and LF Git checkouts.
The fixed input list excludes machine measurements and progress records.
"""

import hashlib
from pathlib import Path

from locomotion.freeze import _raw_digests, canonical_json, fingerprint, validate_language
from locomotion.runtime import COUNT, log, read, save_json

from .actor import stream


def files_hash(files):
    """Treat only literal line endings in text as platform-specific."""
    return {
        p.as_posix(): fingerprint(p)
        if p.suffix == ".npz"
        else hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in files
    }


def streams(key):
    """Disjoint reset, uniform control, and two perturbation direction seeds."""
    data = {
        s: [[stream(key, s, i, k) for k in (0, 1, 420, 421)] for i in range(n)]
        for s, n in COUNT.items()
    }
    ids = [x for split in data.values() for row in split for x in row]
    if len(set(ids)) != len(ids):
        raise ValueError("A random stream collided in this transfer task")
    return data


def _inputs(root):
    """Verify every trial and paired archive against its contemporaneous phase manifest."""
    fixed = []
    for phase in ("pilot", "controls", "discovery", "validation", "edits/discovery", "rules"):
        path = root / phase / "summary.json"
        report = read(path)
        if report["key"] != root.name or not report["complete"] or not report.get("pass", True):
            raise ValueError(f"{phase} is incomplete or failed")
        fixed.append(path)
        for name, expected in report.get("files", {}).items():
            if expected != fingerprint(root / phase / name):
                raise ValueError(f"Changed trial {phase}/{name}")
        for k, name in (("sample_digest", "sample.npz"), ("effects_digest", "per_start.npz")):
            if k in report and fingerprint(root / phase / name) != report[k]:
                raise ValueError(f"Changed {phase}/{name}")
    fits = read(root / "rules/summary.json")
    if not (fits["actor_verified"] and fits["signed_permutation"] and fits["inverse"]):
        raise ValueError("The fitted model lacks a qualification check")
    fixed.extend(root / f"rules/layer-{i}.json" for i in range(len(fits["widths"])))
    fixed.extend(
        root / "language" / name
        for name in ("frozen.json", "write/model.json", "reader.json", "calibrate/calibration.json")
    )
    return fixed


def manifest(root, prepare=False):
    """Bind split generators, raw language evidence, algorithm code and archived controllers."""
    fixed = _inputs(root)
    if prepare:
        for path in fixed:
            canonical_json(path)
    sources = [
        *sorted(Path("src/transfer").glob("*.py")),
        *sorted(Path("src/locomotion").glob("*.py")),
        Path("scripts/transfer.py"),
        Path("scripts/transfer_setup.py"),
        Path("uv.lock"),
        Path("reports/transfer-protocol.md"),
        Path("reports/preregistration.md"),
        Path("configs/transfer.json"),
        Path("results/sources/transfer.json"),
    ]
    return {
        "key": root.name,
        "sha256": files_hash([*fixed, *sources]),
        "language_evidence": _raw_digests(root),
        "streams": streams(root.name),
    }


def verify(root):
    """Fail closed on any change after the freeze."""
    record = read(root / "freeze.json")
    if record != manifest(root):
        raise ValueError("Transfer input changed. Retain the original and document the amendment.")
    return record


def create(root):
    """Require exact offline writer and calibration replay without inspecting any test output."""
    target = root / "freeze.json"
    if target.exists():
        return verify(root)
    if any((root / s).exists() for s in ("test", "score", "edits/test", "language/judge", "circuit")):
        raise ValueError("Held-out observations predate the freeze")
    from dotenv import load_dotenv

    from .text import Study

    load_dotenv(".env")
    study = Study(root, root.name)
    validate_language(root / "language", study.size)
    study.write(None, None)
    study.calibrate(None)
    for name in ("write/model", "reader"):
        info = read(study.folder / f"{name}.json")
        if (
            info["key"] != root.name
            or info["code_sha256"] != fingerprint(Path("src/transfer/text.py"))
            or info["prompts_sha256"] != fingerprint(Path("src/transfer/prompts.py"))
        ):
            raise ValueError("Changed language implementation")
    record = manifest(root, prepare=True)
    save_json(target, record)
    canonical_json(target)
    log(f"{root.name} frozen {fingerprint(target)}")
    return verify(root)
