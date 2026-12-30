"""Check the readout against MuJoCo's actual motor order and each recorded decision."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from gymnasium.envs.mujoco import ant_v4

from locomotion.runtime import read
from publication.command_strip import figure
from publication.film_signals import attach, first_command, signals
from publication.steering_gallery import ordered
from sustained.design import HOLD, WARM


def selected():
    """Match the two protocol orders to their own movie receipts."""
    for key in ("ant-hold", "ant-posture"):
        root = Path("results") / key
        study = {
            "replicate": read(root / "replicate/summary.json"),
            "movies": read(root / "movies.json")["clips"],
        }
        attach(study)
        for j, (row, clip) in enumerate(
            zip(study["replicate"]["outcomes"], study["movies"], strict=True)
        ):
            yield clip, j, row["candidate"]


def test_each_motor_and_hidden_reading_matches_the_held_and_control_traces():
    # https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/assets/ant.xml
    tree = ElementTree.parse(Path(ant_v4.__file__).parent / "assets/ant.xml")
    joints = [x.attrib["joint"] for x in tree.findall("actuator/motor")]
    names = set()
    for clip, j, c in selected():
        result = clip["signals"]
        names.add(c["name"])
        assert result["motors"] == joints
        assert result["start"] == WARM and len(result["before"]) == HOLD
        with np.load(clip["path"], allow_pickle=False) as t:
            for i, branch in enumerate(("original", f"random{j}", f"full{j}")):
                np.testing.assert_array_equal(result["commands"][i], t[branch + "_actions"][:HOLD])
            np.testing.assert_array_equal(
                np.subtract(result["level"], t[f"full{j}_dose"]), result["before"]
            )
            if "response" in t:
                index = t["names"].tolist().index(f"{j}_full")
                np.testing.assert_array_equal(t["response"][index], result["before"])
            delta = t[f"full{j}_actions"][0].astype(float) - t["original_actions"][0]
            m = int(np.abs(delta).argmax())
            assert result["largest"] == m
            note = first_command(result)
            assert joints[m].replace("_", " ") in note
            assert f"{c['value']:.2f}" in note
    assert len(names) == 10


@pytest.mark.parametrize(
    "error", ["wrong_level", "wrong_input", "bad_action", "changed_size", "padding"]
)
def test_mixed_arms_or_silent_clipping_fail(error):
    clip, j, c = next(selected())
    with np.load(clip["path"], allow_pickle=False) as t:
        values = dict(t)
    if error == "wrong_level":
        values[f"full{j}_dose"][-1] += 0.01
    elif error == "wrong_input":
        values[f"random{j}_state"][0, 0] += 1
    elif error == "bad_action":
        values["original_actions"][0, 0] = 1.01
    elif error == "changed_size":
        values[f"random{j}_magnitude"][1] += 1
    else:
        values[f"full{j}_actions"] = values[f"full{j}_actions"][: HOLD - 1]
    with pytest.raises(ValueError):
        signals(values, j, c)


def test_film_highlight_is_not_assumed_to_be_the_most_frequent_motor():
    """Reconstruct counts using a per-trial Python max and raw command pairs."""
    studies = []
    for key in ("ant-hold", "ant-posture"):
        root = Path("results") / key
        data = {split: read(root / split / "summary.json") for split in ("replicate", "bearings")}
        data["movies"] = read(root / "movies.json")["clips"]
        # Both published study readers validate and strip this field before attaching films.
        data["replicate"].pop("hashes")
        attach(data)
        studies.append(data)
        for j, clip in enumerate(data["movies"]):
            s = clip["signals"]
            counts = [0] * len(s["motors"])
            for idx in range(data["replicate"]["n"]):
                with np.load(root / f"replicate/{idx:03}.npz") as f:
                    u, v = f["original_actions"][0], f[f"full{j}_actions"][0]
                    counts[max(range(len(u)), key=lambda i: abs(float(u[i]) - float(v[i])))] += 1
            assert s["counts"] == counts
            if clip["name"] == "ant-foot":
                assert counts[s["largest"]] < max(counts)
            assert f"{counts[s['largest']]} of {sum(counts)}" in first_command(s)
    rows = ordered(*studies)
    picture = ElementTree.fromstring(figure(rows))
    for row, group in zip(rows, picture.findall(".//{*}g[@data-clip]"), strict=True):
        assert group.attrib["data-clip"] == row["name"]
        s = row["clip"]["signals"]
        assert [int(t.text) for t in group.findall(".//{*}text[@data-count]")] == s["counts"]
        assert group.find(".//{*}rect[@data-example]").attrib["data-example"] == str(s["largest"])
