"""Check the exact discovery-constant criterion against every archived policy state.

This is a descriptive check of sampling. No target, rule, interval or inclusion
mask is changed. See reports/reviews/29-constant-responses.md.
"""

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.rollouts import sample_index
from locomotion.runtime import COUNT, read

from .sampling_times import timing

SPLITS = ("discovery", "validation", "test")


def layout(widths, indices):
    """Map flat column IDs to layer and local index without losing silent units."""
    units = [[i, j] for i, width in enumerate(widths) for j in range(width)]
    if any(i < 0 or i >= len(units) for i in indices):
        raise ValueError("Invalid sampled unit")
    return [units[i] for i in indices]


def tally(paths, samples, indices, reference=None):
    """Count changes from one fixed value per unit. Count a trip only once per unit."""
    n = frames = sampled = 0
    for i, (path, sub, ix) in enumerate(zip(paths, samples, indices, strict=True)):
        if not len(path) or not np.isfinite(path).all() or not np.array_equal(path[ix], sub):
            raise ValueError("Stored frame disagrees with the trajectory")
        if not i:
            if reference is None:
                reference = path[0].copy()
            width = path.shape[1]
            first = [None] * width
            trips = np.zeros(width, int)
            different = np.zeros(width, int)
            seen = np.zeros(width, bool)
            lo = hi = path[0]
        if path.shape[1:] != reference.shape:
            raise ValueError("Unit width changed between trials")
        delta = path != reference
        any_change = delta.any(0)
        for j in np.flatnonzero(any_change & (trips == 0)):
            first[j] = [i, int(delta[:, j].argmax())]
        trips += any_change
        different += delta.sum(0)
        seen |= (sub != reference).any(0)
        lo = np.minimum(lo, path.min(0))
        hi = np.maximum(hi, path.max(0))
        frames += len(path)
        sampled += len(ix)
        n += 1
    if not n:
        raise ValueError("No starts")
    return {
        "starts": n,
        "frames": frames,
        "sampled": sampled,
        "lo": lo.tolist(),
        "hi": hi.tolist(),
        "varying": (hi > lo).tolist(),
        "sample_changes": seen.tolist(),
        "different": different.tolist(),
        "trips": trips.tolist(),
        "first_change": first,
    }


def changed(proof, sample=False):
    """Positions refer to the stored list of discovery-constant neurons."""
    return np.flatnonzero(proof["sample_changes" if sample else "different"]).tolist()


def hidden(data, widths):
    """Ant stores layer-major responses together. Transfer actors use one array per layer."""
    if "h" in data:
        h = data["h"]
        if h.shape[1:] != (len(widths), widths[0]):
            raise ValueError("Ant activation shape changed")
        return h.reshape(len(h), -1)
    layers = [data[f"h{i}"] for i in range(len(widths))]
    if [v.shape[1] for v in layers] != widths:
        raise ValueError("Hidden widths disagree")
    return np.column_stack(layers)


def source(root, split):
    """The compact file and the raw trace hashes come from the original study."""
    folder = root / split
    meta = read(folder / "summary.json")
    sample = folder / "sample.npz"
    if not meta["complete"] or fingerprint(sample) != meta["sample_digest"]:
        raise ValueError("Changed or incomplete sample")
    return folder, meta, sample


def audit(root):
    """Read each actor start once. Preserve all counterexamples and their first location."""
    ant = root.name == "ant-sb3"
    if ant:
        with np.load(root / "rules/stats.npz") as stats:
            std = stats["std"]
            widths = [std.shape[1]] * std.shape[0]
    else:
        widths = read(root / "rules/summary.json")["widths"]
        std = np.concatenate([read(root / f"rules/layer-{j}.json")["std"] for j in range(len(widths))])
    ids = np.flatnonzero(std.ravel() == 0)
    out = {"key": root.name, "widths": widths, "units": layout(widths, ids), "splits": {}}
    for split in SPLITS:
        folder, meta, sample = source(root, split)
        with np.load(sample) as data:
            full_sample = hidden(data, widths)
            if split == "discovery":
                np.testing.assert_array_equal(np.ptp(full_sample, axis=0) == 0, std.ravel() == 0)
                reference = full_sample[0, ids]
                out["reference"] = reference.tolist()
            starts = data["start"]
            frame = None if ant else data["frame"]
        if not np.array_equal(np.unique(starts), np.arange(COUNT[split])) or np.any(
            np.diff(starts) < 0
        ):
            raise ValueError("Wrong sampled start sequence")
        paths, subsets, indices = [], [], []
        for i in range(COUNT[split]):
            if ant:
                path = folder / "trips" / f"{i:04d}.npz"
                trace = read(path.with_name(f"{i:04d}-actor.json"))
                expected = trace["trace_digest"]
            else:
                path = folder / "actor" / f"{i:04d}.npz"
                expected = meta["files"]["actor/" + path.name]
            if fingerprint(path) != expected:
                raise ValueError(f"Unverified trajectory {path}")
            with np.load(path) as trial:
                a = hidden(trial, widths)
                if len(a) != max(1, len(trial["action"])):
                    raise ValueError("Missing or repeated frames")
                ix = sample_index(len(trial["action"]))
                select = starts == i
                if frame is not None:
                    np.testing.assert_array_equal(frame[select], ix)
                np.testing.assert_array_equal(a[ix], full_sample[select])
                paths.append(a[:, ids])
                subsets.append(full_sample[select][:, ids])
                indices.append(ix)
        proof = tally(paths, subsets, indices, reference)
        if active := changed(proof):
            proof["timing"] = [timing(paths, indices, reference, j) for j in active]
        proof["sample_digest"] = meta["sample_digest"]
        out["splits"][split] = proof
    return out


def root_for(base, key):
    """Use the verified Ant rerun and only the active transfer set."""
    return base / key if key == "ant-sb3" else base / "transfer" / key
