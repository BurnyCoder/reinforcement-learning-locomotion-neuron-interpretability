"""Build the Ant highlights from measured films, keeping all frames and their timing."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json

from .holds import heading, unit
from .posture import label

MOVIE = "ant-highlights.mp4"


def chapters(clips):
    """Integer milliseconds avoid cumulative rounding at the concatenation points."""
    elapsed, result = 0, []
    for clip in clips:
        if clip["fps"] != 20 or clip["frames"] <= 0:
            raise ValueError("Expected the original 20 Hz encodings")
        end = elapsed + 50 * clip["frames"]
        result.append({"start": elapsed, "end": end, "title": clip["title"]})
        elapsed = end
    return result


def selection(results):
    """Read both full lists in protocol order and retain only evaluated passes."""
    selected = []
    for folder, title in (("ant-posture", label), ("ant-hold", heading)):
        root = results / folder
        report = root / "replicate/summary.json"
        movies = read(root / "movies.json")
        if movies["source"] != fingerprint(report):
            raise ValueError("Film receipt predates the reported results")
        for row, clip in zip(read(report)["outcomes"], movies["clips"], strict=True):
            c = row["candidate"]
            name = f"ant-{c['name']}.mp4"
            if clip["index"] != c["index"] or clip["name"] + ".mp4" != name:
                raise ValueError("Mislabeled example")
            if not row["passed"]:
                continue
            sha = fingerprint(results.parent / "docs" / name)
            if clip["sha256"][name] != sha:
                raise ValueError("Changed source movie")
            warning = " (2x maximum)" if c.get("above") else ""
            selected.append(
                {
                    "file": name,
                    "index": c["index"],
                    "sha256": sha,
                    "frames": clip["frames"],
                    "fps": clip["fps"],
                    "title": f"{unit(c)} - {title(c)}{warning}",
                }
            )
    if not selected or len({c["index"] for c in selected}) != len(selected):
        raise ValueError("Expected distinct passing neurons")
    return selected


def frames(path):
    """Hash decoded pixels using https://ffmpeg.org/ffmpeg-formats.html#framehash-1."""
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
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
        ],
        text=True,
    )
    return [s.rsplit(",", 1)[-1].strip() for s in raw.splitlines() if s and not s.startswith("#")]


def verify_frames(parts, result):
    """A missing, reordered or re-encoded frame invalidates the combined clip."""
    if result != [digest for part in parts for digest in part]:
        raise ValueError("Decoded frames changed during assembly")


def inspect(path, parts):
    """Validate chapters, duration, stream count and every decoded frame."""
    meta = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", path]
        )
    )
    streams = [s for s in meta["streams"] if s["codec_type"] != "data"]
    if len(streams) != 1 or streams[0]["codec_name"] != "h264":
        raise ValueError("Expected a single silent H.264 stream")
    video = streams[0]
    timeline = chapters(parts)
    if (video["width"], video["height"]) != (1600, 960) or video["avg_frame_rate"] != "20/1":
        raise ValueError("Unexpected video size or rate")
    if float(video["duration"]) != timeline[-1]["end"] / 1000:
        raise ValueError("Unexpected montage length")
    for record, ch in zip(meta["chapters"], timeline, strict=True):
        if record["tags"]["title"] != ch["title"] or any(
            float(record[t + "_time"]) != ch[t] / 1000 for t in ("start", "end")
        ):
            raise ValueError("Inaccurate chapter")
    original = [frames(path.parent.parent / p["file"]) for p in parts]
    if [len(f) for f in original] != [p["frames"] for p in parts]:
        raise ValueError("Unexpected source lengths")
    verify_frames(original, frames(path))


def build(results):
    """Concatenate compressed packets and attach chapters per the FFmpeg formats manual.

    https://ffmpeg.org/ffmpeg-formats.html#concat-1
    https://ffmpeg.org/ffmpeg-formats.html#Metadata-1
    """
    parts = selection(results)
    timeline = chapters(parts)
    docs = results.parent / "docs"
    with TemporaryDirectory(dir=docs) as tmp:
        folder = Path(tmp)
        # Input paths are relative to the concat list. Only checked, project-owned names enter it.
        (folder / "clips.ffconcat").write_text(
            "ffconcat version 1.0\n" + "".join(f"file '../{p['file']}'\n" for p in parts),
            encoding="utf-8",
            newline="\n",
        )
        (folder / "chapters.txt").write_text(
            ";FFMETADATA1\n"
            + "".join(
                f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={c['start']}\nEND={c['end']}\ntitle={c['title']}\n"
                for c in timeline
            ),
            encoding="utf-8",
            newline="\n",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "clips.ffconcat",
                "-f",
                "ffmetadata",
                "-i",
                "chapters.txt",
                "-map",
                "0:v:0",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                MOVIE,
            ],
            cwd=folder,
            check=True,
        )
        inspect(folder / MOVIE, parts)
        (folder / MOVIE).replace(docs / MOVIE)
    result = receipt(results, parts)
    save_json(results / "ant-posture/highlights.json", result)
    return result


def receipt(results, parts):
    """Bind the video to source digests, frozen choices, total length and frame count."""
    timeline = chapters(parts)
    return {
        "file": MOVIE,
        "sha256": fingerprint(results.parent / "docs" / MOVIE),
        "sources": parts,
        "chapters": timeline,
        "seconds": timeline[-1]["end"] / 1000,
        "verified_frames": sum(p["frames"] for p in parts),
    }


def validate(results):
    """Reject stale or edited media in the reporting path without re-decoding movies."""
    observed = read(results / "ant-posture/highlights.json")
    if observed != receipt(results, selection(results)):
        raise ValueError("Rebuild the combined Ant video from the checked clips")
    return observed
