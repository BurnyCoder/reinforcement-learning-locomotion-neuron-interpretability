"""Write a silent H.264 movie, one lossless still and a small synchronized GIF."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageSequence

from locomotion.freeze import fingerprint


def probe(path):
    """Count decoded video frames to catch incomplete muxing or decoding."""
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(path)]
    )
    (stream,) = json.loads(raw)["streams"]
    return stream


def encode(stem, frames, size, n, still, rate=10, preview_width=840):
    """One source pose per input image. Double frames at output without motion interpolation.

    https://ffmpeg.org/ffmpeg-formats.html#rawvideo
    https://ffmpeg.org/ffmpeg-filters.html#palettegen
    https://ffmpeg.org/ffmpeg-filters.html#paletteuse
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    ff = ["ffmpeg", "-v", "error", "-xerror", "-y"]
    w, h = size
    if not (0 <= still < n and 100 % rate == 0):
        raise ValueError("Invalid movie time base")
    with TemporaryDirectory(dir=stem.parent) as tmp:
        base = Path(tmp) / stem.name
        movie, png, gif = [base.with_suffix(ext) for ext in (".mp4", ".png", ".gif")]
        cmd = ff + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(rate),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            f"fps={2 * rate}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "5",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, image in enumerate(frames):
                if image.size != size or image.mode != "RGB":
                    raise ValueError("Mismatched frame dimensions or mode")
                if i == still:
                    image.save(png)
                proc.stdin.write(image.tobytes())
                count += 1
        if proc.returncode or count != n:
            raise ValueError(f"Expected {n} poses, received {count}. Encoder exited {proc.returncode}")
        stream = probe(movie)
        if not (
            stream["codec_name"] == "h264"
            and stream["pix_fmt"] == "yuv420p"
            and int(stream["nb_read_frames"]) == 2 * n
            and (stream["width"], stream["height"]) == size
            and abs(float(stream["duration"]) - n / rate) < 1e-4
        ):
            raise ValueError("Movie validation failed")
        # Use the first of each repeated pair. One global palette avoids flashes in the text.
        filters = (
            f"[0:v]select='not(mod(n,2))',setpts=N/({rate}*TB),scale={preview_width}:-2:flags=lanczos,"
            "split[a][b];[a]palettegen=reserve_transparent=1:max_colors=224[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        )
        subprocess.run(
            ff
            + ["-i", str(movie), "-filter_complex", filters, "-r", str(rate), "-loop", "0", str(gif)],
            check=True,
        )
        with Image.open(gif) as animation:
            duration = sum(im.info["duration"] for im in ImageSequence.Iterator(animation))
            if duration != 1000 * n / rate or animation.info.get("loop") != 0:
                raise ValueError(f"Invalid GIF duration or loop {duration}")
        digest = {}
        for p in (movie, png, gif):
            digest[p.name] = fingerprint(p)
            p.replace(stem.parent / p.name)
    return {
        "poses": n,
        "frames": 2 * n,
        "fps": 2 * rate,
        "seconds": n / rate,
        "size": size,
        "still": still,
        "sha256": digest,
    }
