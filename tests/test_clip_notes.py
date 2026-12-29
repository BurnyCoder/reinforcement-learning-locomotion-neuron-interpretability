"""Check what the README says about the exact trajectories visible in the films."""

import copy
from pathlib import Path

import pytest

from locomotion.runtime import read
from publication.clip_notes import describe_clip, read_clip
from publication.steering_gallery import gallery, ordered


def studies():
    """Use the published selections, not a second choice of convenient examples."""
    for name in ("ant-hold", "ant-posture"):
        root = Path("results") / name
        study = {p: read(root / p / "summary.json") for p in ("replicate", "bearings")}
        study["movies"] = read(root / "movies.json")["clips"]
        yield study


def test_new_captions_explain_each_clip_and_time_outcomes():
    old, new = studies()
    text = gallery(old, new)
    assert "How to watch the Ant clips" in text
    assert "0.20" in text and "2.20" in text
    for row in ordered(old, new):
        note = describe_clip(row)
        assert note in text
        for steps, hit in zip(row["clip"]["decisions"], row["clip"]["arrived"], strict=True):
            assert f"{steps * 0.05:.2f} s" in note
            if not hit:
                assert "no arrival" in note
    assert "clockwise" in text and "counterclockwise" in text
    assert "mean height" in text and "lowest" in text


def test_angular_difference_and_lower_stance_use_physical_values():
    """Independently checked at the release pose and across the hold, respectively."""
    rows = {r["name"]: r for r in ordered(*studies())}
    assert read_clip(rows["rotation"]) == pytest.approx([-40.56, -37.83, 13.79], abs=0.01)
    assert read_clip(rows["crouch"]) == pytest.approx([0.588, 0.555, 0.375], abs=0.001)
    assert read_clip(rows["hip"]) == pytest.approx([23.469, -4.159, -21.808], abs=0.001)
    assert read_clip(rows["inversion"]) == pytest.approx([0, 0, 0])


@pytest.mark.parametrize("field", ["arrived", "decisions", "effect"])
def test_stale_video_labels_do_not_ship(field):
    changed = copy.deepcopy(ordered(*studies())[0])
    clip = changed["clip"]
    if field == "effect":
        clip[field] *= -1
    elif field == "decisions":
        clip[field][1] += 1
    else:
        clip[field][2] = not clip[field][2]
    with pytest.raises(ValueError):
        describe_clip(changed)
