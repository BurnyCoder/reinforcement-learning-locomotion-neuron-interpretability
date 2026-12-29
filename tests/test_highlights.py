"""Check cumulative video times, input membership and real frame identity."""

import pytest
from publication.highlights import chapters, verify_frames


def test_chapters():
    clips = [
        {"frames": 144, "fps": 20, "title": "First"},
        {"frames": 250, "fps": 20, "title": "Second"},
    ]
    assert chapters(clips) == [
        {"start": 0, "end": 7200, "title": "First"},
        {"start": 7200, "end": 19700, "title": "Second"},
    ]
    with pytest.raises(ValueError):
        chapters([*clips, {"frames": 15, "fps": 17, "title": "Bad rate"}])


def test_repeated_frames_still_count():
    verify_frames([["a", "a"], ["b"]], ["a", "a", "b"])
    for changed in (["a", "b"], ["a", "b", "a"], ["a", "a", "b", "b"]):
        with pytest.raises(ValueError):
            verify_frames([["a", "a"], ["b"]], changed)
