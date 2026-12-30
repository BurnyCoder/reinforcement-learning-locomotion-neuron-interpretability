"""Lock seeds, peer rosters and code before observing new trajectories.

The candidate identities and thresholds come from reports/hopper-hold-protocol.md.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json
from transfer.lock import streams
from transfer.trials import sample

ROOT = Path("results/hopper-hold")
SOURCE = Path("results/transfer/hopper")
COUNT = 64
DRAWS = 8
STEPS = 1000
TARGETS = ((0, 77), (1, 233))
BURST = (1, 172)


def seeds():
    """Reject intersections with previous and reserved streams, including H4."""
    values = np.array(
        [
            [
                np.random.SeedSequence([20261229, 961, i, j]).generate_state(1)[0]
                for j in range(1 + 2 * DRAWS)
            ]
            for i in range(COUNT)
        ],
        dtype=np.uint32,
    )
    previous = np.concatenate(list(streams("hopper").values()))
    if np.unique(values).size != values.size or np.intersect1d(previous, values).size:
        raise ValueError("Repeated seed")
    return values


def axes(values, n):
    """Reuse the same draw throughout its own branch, without clipping hidden states."""
    a = np.stack([np.random.default_rng(s).standard_normal(n) for s in values])
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def matched(h, unit):
    """Match both nonzero frequency and the RMS size of an ordinary zero ablation."""
    h = np.asarray(h, float)
    if not np.isfinite(h).all() or h.min() < 0 or h.shape[1] <= DRAWS:
        raise ValueError("Expected finite ReLU outputs for candidate and peers")
    stats = np.column_stack(((h > 0).mean(0), np.sqrt(np.mean(h * h, axis=0))))
    ranks = rankdata(stats, axis=0, method="average") / len(stats)
    d = np.square(ranks - ranks[unit]).sum(1)
    d[unit] = np.inf
    return np.argsort(d, kind="stable")[:DRAWS].tolist()


def proposal():
    """Both the peer pool and the original policy come only from the fixed archive."""
    raw = sample(SOURCE, "discovery")
    selected = read(SOURCE / "edits/test/summary.json")["candidates"]
    if tuple((a["layer"], a["unit"]) for a in selected) != TARGETS:
        raise ValueError("Candidate mismatch")
    if np.any(raw["h1"][:, BURST[1]]):
        raise ValueError("Unexpected activity in discovery sample")
    lists = [matched(raw[f"h{l}"], u) for l, u in TARGETS]
    # Normalize line endings for identical code checks across Windows and Linux.
    files = [
        *Path("src/hopper_hold").glob("*.py"),
        *Path("src/transfer").glob("*.py"),
        Path("scripts/hopper_hold.py"),
        Path("reports/hopper-hold-protocol.md"),
        SOURCE / "freeze.json",
        Path("results/sources/transfer.json"),
        Path("uv.lock"),
    ]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in sorted(files)
    }
    return {
        "seeds": seeds().tolist(),
        "peers": lists,
        "targets": TARGETS,
        "burst": BURST,
        "sample": fingerprint(SOURCE / "discovery/sample.npz"),
        "hashes": hashes,
    }


def locked(create=False):
    """Never regenerate a lock silently. Verify again on resume and audit."""
    import json

    value = json.loads(json.dumps(proposal()))
    path = ROOT / "freeze.json"
    if create and not path.exists():
        save_json(path, value)
    if value != read(path):
        raise ValueError("Frozen experiment changed")
    return value
