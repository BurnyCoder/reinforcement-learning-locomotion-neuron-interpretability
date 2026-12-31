"""Verify sampled Ant hold levels, raw time indices and media identities without inference.

The sampling and level definitions are in reports/ant-clamp-protocol.md and
reports/ant-posture-protocol.md. No policy, renderer or prior review is imported.
"""

import hashlib
import json
import os
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)

import numpy as np

DISCOVERY = Path("results/ant-sb3/discovery")
DOCS = Path("docs")


def read(path):
    """Decode original records with their declared UTF-8 encoding."""
    return json.loads(path.read_bytes())


def sha(path):
    """Compare exact bytes to the recorded digest, including the original MP4 and GIF."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def discovery():
    """Check that the sampled rows are drawn from the archived trips and recover full maxima."""
    info = read(DISCOVERY / "summary.json")
    assert info["complete"] and sha(DISCOVERY / "sample.npz") == info["sample_digest"]
    with np.load(DISCOVERY / "sample.npz") as sample:
        ids, h = sample["start"], sample["h"]
    np.testing.assert_array_equal(np.unique(ids), np.arange(info["starts"]))
    maxima, nframes = [], 0
    for i in range(info["starts"]):
        path = DISCOVERY / f"trips/{i:04d}.npz"
        row = read(DISCOVERY / f"trips/{i:04d}-actor.json")
        assert sha(path) == row["trace_digest"]
        with np.load(path) as trace:
            data = trace["h"]
            assert len(data) == max(row["steps"], 1)
            grid = np.linspace(0, len(data) - 1, min(32, len(data))).round().astype(int)
            np.testing.assert_array_equal(data[grid], h[ids == i])
            maxima.append(data.max(axis=0))
            nframes += len(data)
    return h, 1 / np.bincount(ids)[ids], np.stack(maxima), nframes


def dose(kind, x, weights):
    """Weighted empirical quantile with equal mass per trip, or a multiple of the sample maximum."""
    if kind == "99.5th percentile":
        order = np.argsort(x)
        i = np.searchsorted(np.cumsum(weights[order]), 0.995 * weights.sum())
        return float(x[order[i]])
    return {"maximum": 1, "twice maximum": 2}[kind] * float(x.max())


def verify_clip(clip, sampled, weights, maxima, index):
    """Check the selected trip, hold, three panel clocks and source bytes against saved records."""
    root = Path("results") / clip["study"]
    slot, start = clip["slot"], clip["start"]
    row = read(root / "replicate/summary.json")["outcomes"][slot]
    target = row["candidate"]
    layer, unit = target["layer"], target["unit"]
    assert clip["neuron"] == f"L{layer} U{unit}" and clip["passed"] == row["passed"]
    x = sampled[:, layer, unit]
    peak = maxima[:, layer, unit]
    held = dose(target["level"], x, weights)
    assert target["value"] == held and clip["level"].split()[0] == f"{held:.3f}"
    movie = next(m for m in read(root / "movies.json")["clips"] if m["name"] == clip["name"])
    effects = np.array(clip["replicate"])
    assert abs(effects[start] - np.median(effects)) <= np.min(abs(effects - np.median(effects))) + 1e-12
    assert start == movie["start"] and movie["index"] == target["index"]
    np.testing.assert_allclose(movie["effect"], effects[start], atol=1e-12, rtol=0)
    path = root / f"replicate/{start:03d}.npz"
    assert path == Path(movie["path"]) and sha(path) == movie["digest"]
    with np.load(path) as trace:
        names = ["original", f"random{slot}", f"full{slot}"]
        warm = len(trace["warm_actions"])
        change = trace[f"full{slot}_dose"]
        assert warm == index["warm"] and warm + len(change) == index["release"]
        np.testing.assert_allclose(trace[f"full{slot}_original"] + change, held, atol=1e-6, rtol=0)
        assert [bool(trace[f"{k}_hit"]) for k in names] == movie["arrived"]
        assert [warm + len(trace[f"{k}_actions"]) for k in names] == movie["decisions"]
    for name, digest in movie["sha256"].items():
        assert sha(DOCS / name) == digest
    assert movie["poses"] == max(movie["decisions"]) + 1
    assert movie["frames"] / movie["fps"] == movie["seconds"]
    assert np.isclose(movie["seconds"] / movie["poses"], 2 * index["dt"])
    return {
        "name": movie["name"],
        "neuron": clip["neuron"],
        "start": start,
        "passed": row["passed"],
        "level": target["level"],
        "held": held,
        "sample_max": float(x.max()),
        "full_max": float(peak.max()),
        "full_max_trip": int(peak.argmax()),
        "times_s": [round(n * index["dt"], 4) for n in movie["decisions"]],
        "arrived": movie["arrived"],
        "hashes": movie["sha256"],
        "frames": movie["frames"],
        "fps": movie["fps"],
    }


def highlights(clips):
    """Verify source order, per-chapter clocks and the combined highlight reel's file digest."""
    record = read(Path("results/ant-posture/highlights.json"))
    assert sha(DOCS / record["file"]) == record["sha256"]
    elapsed = 0
    selected = [c for c in clips if c["passed"]]
    for clip, source, chapter in zip(selected, record["sources"], record["chapters"], strict=True):
        assert clip["name"] + ".mp4" == source["file"]
        assert clip["hashes"][source["file"]] == source["sha256"]
        assert clip["frames"] == source["frames"] and clip["fps"] == source["fps"]
        assert chapter["start"] == elapsed
        elapsed += 1000 * source["frames"] / source["fps"]
        assert chapter["end"] == elapsed
    assert elapsed / 1000 == record["seconds"]
    return {"duration_s": record["seconds"], "sha256": record["sha256"], "clips": len(selected)}


def report(data):
    """Render the review from the same machine-readable comparison."""
    clips = data["clips"]
    higher = sum(c["full_max"] > c["sample_max"] for c in clips)
    intro = f"""# Ant film levels and clocks

The hold levels match the [path](../ant-clamp-protocol.md) and [posture](../ant-posture-protocol.md) protocols. **Maximum means the largest response in the discovery sample.** For {higher} of the {len(clips)} filmed neurons an unmodified discovery trip reached a higher value between sampled observations. Both doubled levels still exceed their respective full discovery maxima. This observation concerns these recorded trips only.

The [calculation](../../scripts/verify_film_levels.py) recovered the sampled observations from [original trips](../../results/ant-sb3/discovery/trips/) and compared all {data["sample_frames"]:,} [sampled rows](../../results/ant-sb3/discovery/sample.npz) with the full set of {data["full_frames"]:,} recorded rows. Both include the initial observation for starts already at the target. The percentile uses equal weight per trip. Clip order follows the [viewer](../../docs/poses/index.json). The final column links to a trip reaching the full maximum.

| Film | Neuron | Hold rule | Held | Sample maximum | Full maximum | Trip |
| --- | --- | --- | ---: | ---: | ---: | ---: |"""
    table = []
    for c in clips:
        i = c["full_max_trip"]
        table.append(
            f"| [{c['name']}](../../docs/{c['name']}.mp4) | {c['neuron']} | {c['level']} "
            f"| {c['held']:.4f} | {c['sample_max']:.4f} | {c['full_max']:.4f} "
            f"| [{i}](../../results/ant-sb3/discovery/trips/{i:04d}.npz) |"
        )
    reel = data["highlights"]
    end = f"""## What the media checks establish

The [path](../../results/ant-hold/movies.json) and [posture](../../results/ant-posture/movies.json) manifests match the GIF, MP4, PNG and selected trial bytes. Each start is nearest its viewer distribution’s median effect. Original, random and held trajectories match the recorded panel lengths and arrival flags. Adding the saved change to each pre-edit response recovers the intended level throughout each filmed hold.

The [highlight reel](../../results/ant-posture/highlights.json) combines {reel["clips"]} passing clips over {reel["duration_s"]:.1f} seconds. Frame counts and chapter times agree with the recorded half-speed playback. The checks use metadata and file digests. They do not decode pixels or establish the scientific effect from the selected clips.

Run `uv run --frozen python scripts/verify_film_levels.py` from the repository root to regenerate this table and the [per-panel records](../../results/independent/film_levels.json)."""
    return intro + "\n" + "\n".join(table) + "\n\n" + end + "\n"


def main():
    """Require all checks to pass before writing any review artifacts."""
    if not __debug__:
        raise RuntimeError("Run without -O to keep integrity checks enabled")
    index = read(DOCS / "poses/index.json")
    h, weights, peaks, n = discovery()
    clips = [verify_clip(c, h, weights, peaks, index) for c in index["clips"]]
    result = {
        "sample_frames": len(h),
        "full_frames": n,
        "clips": clips,
        "highlights": highlights(clips),
    }
    path = Path("results/independent/film_levels.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    Path("reports/reviews/independent-film-levels.md").write_text(
        report(read(path)), encoding="utf-8", newline="\n"
    )
    print("Verified", path, flush=True)


if __name__ == "__main__":
    main()
