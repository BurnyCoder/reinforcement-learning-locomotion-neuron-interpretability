"""Verify the frozen experimental inputs from files in the release itself."""

from locomotion.freeze import fingerprint
from locomotion.runtime import read


def verify_contents(folder):
    """Report the exact file and request counts separately from the stream checks."""
    root = folder / "results/ant-sb3"
    digest = root / "freeze.json"
    manifest = read(digest)
    for name, expected in manifest["sha256"].items():
        if fingerprint(folder / name) != expected:
            raise ValueError(f"Different content at {name}")
    return {
        "inputs": len(manifest["sha256"]),
        "manifest_sha256": fingerprint(digest),
        "writer_records": sum(1 for _ in (root / "language/write").glob("????.json")),
        "calibration_requests": sum(1 for _ in (root / "language/calibrate").glob("*/*/??.json")),
    }
