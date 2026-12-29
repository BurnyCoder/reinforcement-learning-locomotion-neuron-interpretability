"""Byte-identical bundles of original simulator trials for GitHub and the Hub.

The source repository contains the phase manifests and analysis samples.
The complete long trajectories have individual hashes in the phase manifests
and are distributed as release assets to avoid a multi-gigabyte source clone.
https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases
"""

import hashlib
import re
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from locomotion.freeze import fingerprint
from locomotion.runtime import read

KEYS = ("pointmass", "swimmer", "hopper", "walker")
PHASES = ("discovery", "validation", "test")
REPO = "BurnyCoder/reinforcement-learning-locomotion-neuron-interpretability"
DATA = "BurnyCoder/locomotion-neuron-interpretability"
TAG = "transfer-traces-v1"


def _ordered(records):
    """Only take the contiguous indexed actor series from a complete phase."""
    names = sorted(records)
    if not names or names != [f"actor/{i:04d}.npz" for i in range(len(names))]:
        raise ValueError("Unexpected trajectory member")
    if any(not re.fullmatch("[a-f0-9]{64}", v) for v in records.values()):
        raise ValueError("Invalid trial hash")
    return names


def pack(folder, cache):
    """The inside files already use compression. Do not recompress or store OS metadata."""
    report = read(folder / "summary.json")
    key, phase = folder.parent.name, folder.name
    if not (
        key in KEYS
        and phase in PHASES
        and report["complete"]
        and report["key"] == key
        and report["stage"] == phase
    ):
        raise ValueError("Invalid trajectory phase")
    records = report["files"]
    names = _ordered(records)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / f"{key}-{phase}.tmp"
    with ZipFile(temporary, "w", compression=ZIP_STORED) as z:
        for name in names:
            path = folder / name
            if path.resolve().parent != folder.resolve() / "actor" or path.is_symlink():
                raise ValueError("Unexpected file location")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != records[name]:
                raise ValueError("Changed original trajectory")
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, content)
    if temporary.stat().st_size >= 2**31:
        raise ValueError("Split this asset before publishing")
    sha = fingerprint(temporary)
    archive = cache / f"{key}-{phase}-{sha[:16]}.zip"
    receipt = {
        "key": key,
        "stage": phase,
        "trials": len(records),
        "bytes": temporary.stat().st_size,
        "sha256": sha,
        "name": archive.name,
        "github": f"https://github.com/{REPO}/releases/download/{TAG}/{archive.name}",
        "hub": f"https://huggingface.co/datasets/{DATA}/resolve/main/archives/{archive.name}",
    }
    validate(temporary, receipt, records)
    temporary.replace(archive)
    return archive, receipt


def validate(archive, receipt, records):
    """Verify every original NPZ, archive identity and exact membership before extraction."""
    names = _ordered(records)
    if archive.stat().st_size != receipt["bytes"] or fingerprint(archive) != receipt["sha256"]:
        raise ValueError("Changed bundle")
    with ZipFile(archive) as z:
        if names != z.namelist():
            raise ValueError("Unexpected zip members")
        for name in names:
            if z.getinfo(name).compress_type != ZIP_STORED:
                raise ValueError("Unexpected compression")
            with z.open(name) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != records[name]:
                    raise ValueError("Changed trial")
    return True


def restore(archive, folder, receipt, records):
    """A repeated fetch may fill gaps but must not overwrite differing local files."""
    validate(archive, receipt, records)
    parent = folder / "actor"
    parent.mkdir(parents=True, exist_ok=True)
    if parent.resolve() != folder.resolve() / "actor":
        raise ValueError("Unexpected actor directory")
    with ZipFile(archive) as z:
        for name, expected in records.items():
            path = folder / name
            if path.is_symlink() or path.exists() and fingerprint(path) != expected:
                raise ValueError(f"Local file differs at {name}")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(z.read(name))
                if fingerprint(path) != expected:
                    raise ValueError(f"Restore verification failed for {name}")
