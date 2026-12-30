"""Check the readout against MuJoCo's actual motor order and each recorded decision."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from gymnasium.envs.mujoco import ant_v4

from locomotion.runtime import read
from publication.film_signals import attach, first_command, signals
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
