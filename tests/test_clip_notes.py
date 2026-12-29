"""Check what the README says about the exact trajectories visible in the films."""

import copy
from pathlib import Path

import numpy as np
import pytest

from locomotion.runtime import read
from posture.geometry import signals
from publication.clip_notes import describe_clip, read_clip
from publication.hold_movie import series
from publication.steering_gallery import gallery, ordered
from sustained.design import HOLD, WARM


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


def test_all_screen_values_equal_the_graph_and_every_first_hit():
    """Rebuild the means, peaks, changes at release and arrivals from the actual poses."""
    for row in ordered(*studies()):
        clip, slot = row["clip"], row["slot"]
        feature = row["candidate"].get("feature")
        measured = []
        with np.load(clip["path"]) as data:
            for j, arm in enumerate(("original", f"random{slot}", f"full{slot}")):
                q = data[arm + "_state"]
                assert clip["decisions"][j] == len(q) - 1 + WARM
                distances = np.linalg.norm(q[:, :2] - data["goal"], axis=1)
                assert not (distances[:-1] < 0.2).any()
                assert (distances[-1] < 0.2) == clip["arrived"][j]
                if feature in (None, 0):
                    poses = np.vstack((data["warm"][:-1], q))
                    changes = series(poses, data["axis"])[WARM + HOLD]
                    value = changes[slot if feature is None else 0]
                else:
                    trace = signals(q[1 : HOLD + 1], data["axis"])[:, feature]
                    value = trace.max() if row["name"] == "spring" else trace.mean()
                # The plot uses positive height and forward travel even for a predicted drop.
                measured.append(-value if row["name"] in ("crouch", "delay") else value)
        np.testing.assert_allclose(measured, read_clip(row), rtol=0, atol=1e-10)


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
