"""Check playback length and fail instead of publishing truncated comparisons."""

import shutil

import pytest
from PIL import Image, ImageSequence

from publication.film import encode


@pytest.mark.skipif(
    not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="video publication requires FFmpeg"
)
def test_video_accepts_all_frames_and_makes_exact_preview(tmp_path):
    stem = tmp_path / "proof"
    frames = [Image.new("RGB", (160, 96), (20 * i, 80, 40)) for i in range(7)]
    with pytest.raises(ValueError):
        encode(stem, iter(frames[:-1]), (160, 96), 7, 3, 10, 160)
    assert not stem.with_suffix(".mp4").exists()
    info = encode(stem, iter(frames), (160, 96), 7, 3, 10, 160)
    assert info["frames"] == 14 and info["poses"] == 7
    assert len(info["sha256"]) == 3
    with Image.open(stem.with_suffix(".png")) as still:
        assert still.getpixel((40, 40)) == (60, 80, 40)
    with Image.open(stem.with_suffix(".gif")) as gif:
        assert sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif)) == 700
