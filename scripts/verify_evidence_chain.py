"""Reconcile study locks, first publication, reset identities and every sampled frame.

Read only original records. No imports from the experiment or prior review modules.
Run after restoring the full transfer archives as described in docs/transfer.md.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

RESULTS = Path("results")
SPLITS = {"pilot": 32, "discovery": 256, "validation": 128, "test": 256}
SNAPSHOT = "c45201aecc12219f7b402e5e40e519a8f05ef2bc"


def read(path):
    """Always decode archived text as UTF-8, including on Windows."""
    return json.loads(path.read_text(encoding="utf-8"))


def verify_pin(path, expected, normalize=False):
    """Follow src/transfer/lock.py for text and use exact bytes for numerical arrays."""
    raw = path.read_bytes()
    if normalize and path.suffix in {".json", ".py", ".md", ".lock"}:
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")


def unique_starts(rows):
    """Catch repeated seeds even across columns such as body and goal."""
    seeds = np.asarray(rows).ravel()
    if np.unique(seeds).size != seeds.size:
        raise ValueError("duplicate seed in frozen reset streams")


def verify_frames(sample, trajectory, index):
    """Recover the registered grid, including a single initial state for an instant hit."""
    steps = len(trajectory["action"])
    grid = np.linspace(0, max(0, steps - 1), max(1, min(32, steps))).round().astype(int)
    mask = sample["start"] == index
    for field in sample:
        if field != "start":
            expected = grid if field == "frame" else trajectory[field][grid]
            np.testing.assert_array_equal(sample[field][mask], expected, err_msg=f"{index}/{field}")


def publication_history(locks):
    """Find first Git additions at the reviewed revision, independent of author timestamps.

    https://git-scm.com/docs/git-log and https://git-scm.com/docs/git-merge-base
    """
    outcomes = {
        "ant-posture": "replicate",
        "ant-hold": "replicate",
        "point-hold": "replicate",
        "ars-circuit": "circuit",
        "foot-goal": "",
        "hopper-hold": "",
    }
    tests = {}
    for lock in locks:
        root = lock.parent
        if root.parent.name == "rule-fields":
            root = RESULTS / root.name if root.name == "ant-sb3" else RESULTS / "transfer" / root.name
        tests[lock] = root / outcomes.get(root.name, "test") / "summary.json"
    filenames = sorted({p.as_posix() for p in [*locks, *tests.values()]})
    log = subprocess.check_output(
        [
            "git",
            "log",
            "--reverse",
            "--diff-filter=A",
            "--format=commit:%H",
            "--name-only",
            SNAPSHOT,
            "--",
            *filenames,
        ],
        text=True,
    )
    first = {}
    for line in log.splitlines():
        if line.startswith("commit:"):
            commit = line.split(":")[1]
        elif line:
            first.setdefault(Path(line), commit)
    history = {}
    for lock, test in tests.items():
        start, end = first[lock], first[test]
        earlier = (
            start != end
            and subprocess.run(
                ["git", "merge-base", "--is-ancestor", start, end], check=False
            ).returncode
            == 0
        )
        history[lock.as_posix()] = {
            "lock": start,
            "outcome": test.as_posix(),
            "result": end,
            "lock_precedes_summary": earlier,
        }
    return history


def provenance():
    """Check all declared file maps, including the later nested intervention manifests."""
    locks = sorted(RESULTS.rglob("freeze.json"))
    history = publication_history(locks)
    for lock in locks:
        data = read(lock)
        pins = next(data[k] for k in ("sha256", "sources", "hashes", "inputs", "source") if k in data)
        pins = pins.get("files", pins)
        for key, digest in pins.items():
            if key == "policy":
                # The actual state dictionary is checked independently by controller replay.
                np.testing.assert_equal(
                    digest, read(RESULTS / "reference/comparison-0.29.1.json")["policy"]
                )
            else:
                verify_pin(Path(key), digest, normalize=lock.parent != RESULTS / "ant-sb3")
        history[lock.as_posix()]["file_pins"] = len(pins) - int("policy" in pins)
    return history


def validate_policy(root):
    """Match recorded outcomes, full trial digests and compact analysis arrays by reset."""
    streams = read(root / "freeze.json")["streams"]
    unique_starts([row for split in SPLITS for row in streams[split]])
    ant = root.name == "ant-sb3"
    summary = {}
    origins = set()
    for split, count in SPLITS.items():
        folder = root / split
        info = read(folder / "summary.json")
        verify_pin(folder / "sample.npz", info["sample_digest"])
        with np.load(folder / "sample.npz") as file:
            sample = dict(file)
        np.testing.assert_array_equal(np.unique(sample["start"]), np.arange(count))
        if np.any(np.diff(sample["start"]) < 0):
            raise ValueError("Unsorted sample rows")
        for i, seeds in enumerate(streams[split]):
            if ant:
                row = read(folder / f"trips/{i:04d}-actor.json")
                np.testing.assert_equal([row["body_seed"], row["goal_seed"]], seeds[:2])
                file, digest = folder / f"trips/{i:04d}.npz", row["trace_digest"]
            else:
                row = info["rows"]["actor"][i]
                name = f"actor/{i:04d}.npz"
                file, digest = folder / name, info["files"][name]
                np.testing.assert_equal(row["seed"], seeds[0])
            verify_pin(file, digest)
            with np.load(file) as trial:
                verify_frames(sample, trial, i)
                np.testing.assert_equal(row["steps"], len(trial["action"]))
                np.testing.assert_allclose(row["return"], trial["reward"].sum(), atol=1e-8, rtol=1e-12)
                if not ant:
                    np.testing.assert_equal(int(trial["seed"]), seeds[0])
                    np.testing.assert_equal(row["arrived"], bool(trial["arrived"].any()))
                    np.testing.assert_equal(row["fell"], bool(trial["fell"].any()))
        # Equal measured starts could be legitimate, especially for discrete tasks. Report them.
        initial = sample["obs"][np.unique(sample["start"], return_index=True)[1]]
        current = {tuple(obs) for obs in initial}
        summary[split] = {
            "trips": count,
            "rows": len(sample["start"]),
            "repeated_initial_observations": len(origins & current),
        }
        origins.update(current)
        print(root.name, split, summary[split], flush=True)
    return summary


def main():
    """Rebuild only the independent evidence. Missing full archives are an explicit error."""
    history = provenance()
    roots = [RESULTS / "ant-sb3", *sorted(p.parent for p in RESULTS.glob("transfer/*/freeze.json"))]
    samples = {root.name: validate_policy(root) for root in roots}
    out = RESULTS / "independent/evidence_chain.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"snapshot": SNAPSHOT, "history": history, "samples": samples}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
