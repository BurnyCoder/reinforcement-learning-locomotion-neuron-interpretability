"""Protocol, original archives and reconstruction locks for the held-out circuit comparison."""

import hashlib
from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import COUNT, read
from transfer.actor import stream

KEY = "car-ars"
BASE = Path("results/transfer") / KEY
ROOT = Path("results/ars-circuit")
LOCK = ROOT / "freeze.json"
GYM = Path("artifacts/transfer/gym-0.21.0/gym")


def digest(path):
    """Match the GitHub and Hub LF archives. Keep all binary bytes intact."""
    p = Path(path)
    if p.suffix in {".json", ".md", ".py", ".lock"}:
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return fingerprint(p)


def seed_check(make=stream):
    """The streams can be checked for collisions without opening a single environment."""
    seeds = [make(KEY, s, i) for s, n in COUNT.items() for i in range(n)]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated start seed")
    return [make(KEY, "circuit", i) for i in range(COUNT["circuit"])]


def verify_files(files):
    """Refuse a different input or an incomplete check."""
    if not files:
        raise ValueError("Empty file list")
    for path, sha in files.items():
        if digest(path) != sha:
            raise ValueError(f"Changed experimental input {path}")


def inputs():
    """Bind the execution code, source inventory, original splits and physical environment."""
    files = [
        Path(p)
        for p in (
            "uv.lock",
            "reports/preregistration.md",
            "reports/ars-circuit-protocol.md",
            "configs/transfer.json",
            "results/sources/transfer.json",
            "scripts/ars_circuit.py",
            "src/locomotion/runtime.py",
            "src/locomotion/rollouts.py",
            "src/locomotion/freeze.py",
        )
    ]
    for directory in ("src/ars_circuit", "src/transfer"):
        files.extend(sorted(Path(directory).glob("*.py")))
    files.extend(
        [
            BASE / "edits/discovery/summary.json",
            ROOT / "retired/reset-rounding/manifest.json",
            GYM / "envs/classic_control/continuous_mountain_car.py",
            GYM / "utils/seeding.py",
            GYM / "envs/__init__.py",
        ]
    )
    for split in ("discovery", "validation"):
        files.extend([BASE / split / "summary.json", BASE / split / "sample.npz"])
    return {f.as_posix(): digest(f) for f in files}


def original(split, index):
    """Verify every bit of the source trial before any control reuses its states."""
    if split not in ("discovery", "validation"):
        raise ValueError("Only construction splits have archived source trips")
    name = f"actor/{index:04d}.npz"
    f = BASE / split / name
    if fingerprint(f) != read(BASE / split / "summary.json")["files"][name]:
        raise ValueError(f"Changed {split} trial {index}")
    with np.load(f, allow_pickle=False) as data:
        trip = dict(data)
    if int(trip["seed"]) != stream(KEY, split, index) or int(trip["index"]) != index:
        raise ValueError("Incorrect source reset")
    return trip


def locked(sha):
    """The fingerprint must be supplied from the already published lock."""
    if not sha or digest(LOCK) != sha:
        raise ValueError("Missing or incorrect published lock digest")
    lock = read(LOCK)
    if lock["inputs"] != inputs() or seed_check() != lock["seeds"]:
        raise ValueError("Inputs or reserved streams changed")
    verify_files(lock["evidence"])
    return lock
