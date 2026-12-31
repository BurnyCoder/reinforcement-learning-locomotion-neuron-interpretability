"""Verify existing study media on CPU. No rendering, inference or changes to the archive."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import typst
from PIL import Image, ImageSequence

DATA = Path("results")


def read(path):
    return path.read_text(encoding="utf-8")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(actual, expected, path):
    """Report the affected source even when many files are checked in parallel."""
    if actual != expected:
        raise ValueError(f"{path} expected {expected}, found {actual}")


def video(path):
    """Read container metadata and decode every frame in software.

    https://ffmpeg.org/ffmpeg-formats.html#framehash-1
    https://ffmpeg.org/ffmpeg.html#Advanced-Video-options
    """
    probe = ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", path]
    meta = json.loads(subprocess.check_output(probe))
    streams = [s for s in meta["streams"] if s["codec_type"] != "data"]
    gif = path.suffix == ".gif"
    require([s["codec_name"] for s in streams], ["gif" if gif else "h264"], path)
    stream = streams[0]
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-hwaccel",
        "none",
        "-threads",
        "2",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-f",
        "framehash",
        "-hash",
        "sha256",
        "-",
    ]
    lines = subprocess.check_output(args, text=True).splitlines()
    hashes = [line.split(",")[-1].strip() for line in lines if line and not line.startswith("#")]
    require(len(hashes), int(stream["nb_frames"]), path)
    if not gif:
        fps = Fraction(stream["avg_frame_rate"])
        require(float(stream["duration"]), float(len(hashes) / fps), path)
    chapters = [
        {
            "title": ch["tags"]["title"],
            "start": round(float(ch["start_time"]) * 1000),
            "end": round(float(ch["end_time"]) * 1000),
        }
        for ch in meta["chapters"]
    ]
    info = {
        "frames": len(hashes),
        "size": [stream["width"], stream["height"]],
        "seconds": float(stream["duration"]),
        "chapters": chapters,
        "decoded_sha256": hashlib.sha256("".join(hashes).encode()).hexdigest(),
    }
    if not gif:
        info["fps"] = float(fps)
    return info, hashes


def inspect(path):
    """Use the project's vector import engine and Pillow's full raster decoding."""
    hashes = []
    if path.suffix == ".mp4":
        info, hashes = video(path)
    elif path.suffix == ".svg":
        # Import each existing SVG in an in-memory Typst document. No file is emitted.
        data = typst.compile(f'#image("{path.as_posix()}")'.encode(), root=Path.cwd())
        require(data[:4], b"%PDF", path)
        info = {"typst_import": True}
    else:
        with Image.open(path) as image:
            ms = 0
            for frame in ImageSequence.Iterator(image):
                frame.load()
                ms += frame.info.get("duration", 0)
            info = {"frames": image.n_frames, "size": list(image.size)}
            if path.suffix == ".gif":
                require(image.info.get("loop"), 0, path)
                info["seconds"] = ms / 1000
                decoded, _ = video(path)
                for key in ("frames", "size", "seconds"):
                    require(decoded[key], info[key], path)
                info["decoded_sha256"] = decoded["decoded_sha256"]
    return path.name, {**info, "sha256": digest(path)}, hashes


def manifests(files, pixels):
    """Cross-check file digests, duration, linked trajectories, chapters and frame order."""
    movies = set()
    for study in ("ant-hold", "ant-posture", "ars-circuit", "hopper-hold", "point-hold", "car-hold"):
        manifest = DATA / study / ("movies.json" if study.startswith("ant") else "movie.json")
        entry = json.loads(read(manifest))
        for item in entry.get("clips", [entry]):
            name = item["name"]
            movies.add(name + ".mp4")
            for filename, expected in item["sha256"].items():
                require(files[filename]["sha256"], expected, filename)
            for key in ("frames", "size", "fps", "seconds"):
                require(files[name + ".mp4"][key], item[key], name)
            require(files[name + ".gif"]["seconds"], item["seconds"], name)
            require(files[name + ".png"]["size"], item["size"], name)
            if "path" in item and "digest" in item:
                require(digest(Path(item["path"])), item["digest"], name)
    for path in ("ant-posture/highlights.json", "foot-goal/film.json"):
        source = json.loads(read(DATA / path))
        name = source.get("file", source.get("movie"))
        movies.add(name)
        for key in ("sha256", "chapters", "seconds", "frames", "fps", "decoded_sha256"):
            if key in source:
                require(files[name][key], source[key], name)
        if "sources" in source:
            assembled = []
            for row in source["sources"]:
                for key in ("frames", "sha256", "fps"):
                    require(files[row["file"]][key], row[key], name)
                assembled.extend(pixels[row["file"]])
            require(len(assembled), source["verified_frames"], name)
            require(assembled == pixels[name], True, name)
    require(movies, {name for name in files if name.endswith(".mp4")}, "movie coverage")


def levels():
    """Compare displayed Ant edits with sampled and complete pre-action observations."""
    discovery = DATA / "ant-sb3/discovery"
    with np.load(discovery / "sample.npz") as sample:
        sampled = sample["h"].reshape(-1, 1024)
    peaks = []
    decisions = 0
    for path in sorted((discovery / "trips").glob("*.npz")):
        with np.load(path) as archive:
            h = archive["h"].reshape(-1, 1024)
            decisions += len(h)
            peaks.append(h.max(0))
    full = np.max(peaks, axis=0)
    edits = {}
    for study in ("ant-hold", "ant-posture"):
        for c in json.loads(read(DATA / study / "freeze.json"))["chosen"]:
            i = c["index"]
            high = float(sampled[:, i].max())
            if c["level_id"] in (2, 3):
                require(c["value"], high * (c["level_id"] - 1), c["name"])
            edits[c["name"]] = {
                "unit": f"L{c['layer']} U{c['unit']}",
                "held": c["value"],
                "level": c["level"],
                "sample_peak": high,
                "trip_peak": float(full[i]),
                "above_full": bool(c["value"] > full[i]),
            }
    return {"trips": len(peaks), "full": decisions, "sample": len(sampled), "edits": edits}


def main():
    """Inventory tracked files dynamically so new media are included on future releases."""
    tracked = subprocess.check_output(["git", "ls-files", "-z", "docs"], text=True).split("\0")
    paths = [Path(p) for p in tracked if p.endswith((".mp4", ".png", ".gif", ".svg"))]
    files, pixels = {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, info, hashes in pool.map(inspect, paths):
            require(name in files, False, name)
            files[name] = info
            if hashes:
                pixels[name] = hashes
    manifests(files, pixels)
    counts = {ext: sum(p.suffix == ext for p in paths) for ext in (".mp4", ".svg", ".png", ".gif")}
    report = {"counts": counts, "discovery": levels(), "files": files}
    output = DATA / "cpu-release/media.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checked {len(files)} media files. See {output}")


if __name__ == "__main__":
    main()
