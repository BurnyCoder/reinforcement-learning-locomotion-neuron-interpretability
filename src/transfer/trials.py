"""Resumable, single-policy trial collection and qualification gates.

One atomic file per original start and arm. Do not mix test, circuit or
validation samples. No training or weight changes are part of this study.
"""

from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import COUNT, log, read, save_json, save_npz

from .actor import load, stream
from .reference import Reference
from .rollout import collect, compare_controls, statistics, subsample
from .tasks import FEATURES, make

ROOT = Path("results/transfer")
STAGES = {
    "pilot": None,
    "controls": "pilot",
    "discovery": "controls",
    "validation": "discovery",
    "test": "validation",
}


def check_gate(root, stage):
    """Stop when an input is absent. Failed attempts remain in their original directory."""
    if stage not in STAGES:
        raise ValueError(f"Unknown trial phase {stage}")
    previous = STAGES[stage]
    if previous:
        required = read(root / previous / "summary.json")
        if not (required["complete"] and required["pass"]):
            raise ValueError(f"Resolve the failed or incomplete {previous} phase")
    if stage == "test":
        if not (root / "freeze.json").is_file():
            raise FileNotFoundError("Freeze descriptions and calibration before test")
        from .lock import verify

        verify(root)


def aggregate(rows):
    """Keep the original reset as the statistical unit, showing missed goals and time limits."""
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated reset")
    arrival = [r["first"] for r in rows if r["arrived"]]
    result = {
        "starts": len(rows),
        "decisions": sum(r["steps"] for r in rows),
        "first_median": float(np.median(arrival)) if arrival else None,
        **{name: sum(int(r[name]) for r in rows) for name in ("arrived", "fell", "cap")},
    }
    for name in ("steps", "return", "speed", "in_target", "closest", "crossed"):
        if name in rows[0]:
            data = [r[name] for r in rows]
            result[name] = {
                "mean": float(np.mean(data)),
                "sd": float(np.std(data, ddof=1)) if len(rows) > 1 else None,
            }
    if any("reference" in r for r in rows):
        ref = [r["reference"] for r in rows]
        if any(r["steps"] != r["reference"]["decisions"] for r in rows):
            raise ValueError("Missing reference comparison")
        result["reference"] = {
            **{name: sum(v[name] for v in ref) for name in ("decisions", "motors", "hidden_values")},
            **{name: max(v[name] for v in ref) for name in ref[0] if name.startswith("max_")},
            "tolerance": ref[0]["tolerance"],
            "pass": all(v["pass"] for v in ref),
        }
    return result


def validate_record(data, key, split, i, arm, widths):
    """Reject wrong identities, inconsistent endpoints and stale sample dimensions."""
    if (
        int(data["index"]) != i
        or int(data["seed"]) != stream(key, split, i)
        or str(data["arm"]) != arm
        or str(data["key"]) != key
        or str(data["split"]) != split
    ):
        raise ValueError("Trial identity mismatch")
    n = len(data["action"])
    if not (
        0 < n <= int(data["cap"])
        and len(data["reward"]) == n
        and len(data["state"]) == n + 1
        and len(data["arrived"]) == n + 1
        and len(data["fell"]) == n + 1
        and data["obs"].shape == (n, len(FEATURES[key]))
        and np.all(np.abs(data["action"]) <= 1)
    ):
        raise ValueError("Invalid trial dimensions or motor bounds")
    if arm == "actor":
        if (
            data["scaled"].shape != data["obs"].shape
            or data["raw"].shape != data["action"].shape
            or any(data[f"h{j}"].shape != (n, w) for j, w in enumerate(widths))
        ):
            raise ValueError("Missing input, command or hidden values")
        if split == "pilot" and "ref_pass" not in data:
            raise ValueError("Missing pilot control computation")


def sampled(data, widths):
    """All methods receive the same pre-command frames, including both endpoints."""
    ii = subsample(len(data["action"]))
    names = ("obs", "scaled", "raw", "action", *(f"h{i}" for i in range(len(widths))))
    return {
        "start": np.full(len(ii), int(data["index"])),
        "frame": ii,
        **{name: data[name][ii] for name in names},
    }


def execute(key, stage):
    """Run exactly one requested phase. Never release a partially assembled outcome."""
    root = ROOT / key
    check_gate(root, stage)
    split = "pilot" if stage == "controls" else stage
    count = COUNT[split]
    out = root / stage
    env = make(key)
    actor, archive = load(key)
    ref = Reference(actor, archive) if stage == "pilot" else None
    if ref and (ref.spaces[0].shape != (env.width,) or ref.spaces[1].shape != (env.motors,)):
        raise ValueError("Incompatible policy input or output")
    rows = {}
    if stage == "controls":
        rows["actor"] = read(root / "pilot/summary.json")["rows"]["actor"]
    frames = []
    digests = {}
    try:
        for arm in ("zero", "random") if stage == "controls" else ("actor",):
            rows[arm] = []
            for i in range(count):
                name = f"{arm}/{i:04d}.npz"
                path = out / name
                if path.exists():
                    with np.load(path, allow_pickle=False) as f:
                        data = dict(f)
                else:
                    data = collect(env, actor, split, i, arm, ref)
                    data.update(key=key, split=split, arm=arm)
                    save_npz(path, **data)
                validate_record(data, key, split, i, arm, actor.widths)
                if stage == "controls":
                    with np.load(root / "pilot" / f"actor/{i:04d}.npz") as baseline:
                        for field in ("state", "obs"):
                            if not np.array_equal(data[field][0], baseline[field][0]):
                                raise ValueError("The paired control changed the initial state")
                else:
                    frames.append(sampled(data, actor.widths))
                digests[name] = fingerprint(path)
                row = statistics(key, data)
                rows[arm].append(row)
                log(
                    f"{key} {stage} {arm} {i + 1}/{count} steps={row['steps']} reward={row['return']:.3f}"
                )
                save_json(
                    root / "status.json",
                    {"phase": stage, "arm": arm, "completed": i + 1, "total": count},
                )
    finally:
        if ref:
            ref.close()
        env.close()
    by_arm = {arm: aggregate(values) for arm, values in rows.items()}
    result = {
        "key": key,
        "stage": stage,
        "complete": True,
        "pass": True,
        "summary": by_arm,
        "rows": rows,
        "files": digests,
        "widths": actor.widths,
        "fields": FEATURES[key],
    }
    if stage == "controls":
        result["contrast"] = compare_controls(key, rows)
        result["pass"] = result["contrast"]["pass"]
    else:
        if ref:
            result["sb3"] = ref.version
            result["pass"] = by_arm["actor"]["reference"]["pass"]
        sample = out / "sample.npz"
        arrays = {k: np.concatenate([r[k] for r in frames]) for k in frames[0]}
        save_npz(sample, **arrays)
        result["sample_digest"] = fingerprint(sample)
    save_json(out / "summary.json", result)
    log(f"{key} {stage} {by_arm} qualification={result['pass']}")
    if not result["pass"]:
        raise RuntimeError(f"Qualification failed for {key} {stage}. Inspect the saved data.")
    return result


def sample(root, split):
    """Require the complete declared sample from every start, with no silent replacements."""
    record = read(root / split / "summary.json")
    path = root / split / "sample.npz"
    if not (record["complete"] and record["pass"] and record["sample_digest"] == fingerprint(path)):
        raise ValueError(f"The {split} sample is incomplete or changed")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if not np.array_equal(np.unique(data["start"]), np.arange(COUNT[split])):
        raise ValueError("Missing starts")
    return data
