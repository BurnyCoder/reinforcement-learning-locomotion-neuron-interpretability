"""Explain the archived Ant films using the same three trials that appear on screen.

The source of the plotted coordinates is posture.geometry.signals for body
measurements and publication.hold_movie.series for trajectories. See the two
protocols in reports for the prespecified signs and time windows.
"""

import numpy as np

from sustained.design import HOLD, WARM

from .film_signals import first_command
from .hold_gallery import SITE
from .release_notes import caption as after_release


def foot_cases(bearings, slot):
    """Include both signs, with the original reset order breaking ties in the median."""
    shifts = np.array([start[slot][0] for start in bearings["values"]], dtype=float)
    if not (shifts.min() < 0 < shifts.max()) or len(shifts) != bearings["n"]:
        raise ValueError("Check the foot examples against the broader starts")
    link = SITE + "replay.html?clip=ant-foot&set=bearings&start="
    examples = [
        ("Lowest", shifts.argmin()),
        ("Nearest the median", np.argmin(np.abs(shifts - np.median(shifts)))),
        ("Highest", shifts.argmax()),
    ]
    return (
        f"**What if the goal moves?** With targets around the full circle, the same edit raised the marked foot "
        f"on {(shifts > 0).sum()} starts and lowered it on {(shifts < 0).sum()}. "
        "Compare the middle of the distribution with both extremes. The numbers are changes in mean foot height. "
        "These starts also differ in body pose.\n\n"
        + " · ".join(f"[{title} ({shifts[i]:+.3f})]({link}{i})" for title, i in examples)
    )


def seconds(clip):
    """The two exporters name the simulation time step differently."""
    return clip.get("seconds_per_pose") or clip["bare_seconds_per_pose"]


def guide(rows):
    """Distinguish simulator time from playback and the example from the estimate."""
    (dt,) = {seconds(r["clip"]) for r in rows}
    return (
        "### How to watch the Ant clips\n\n"
        "Read each row of robots from left to right. All three start with the **same body pose and goal**. "
        "**Teal** uses the trained controller unchanged. **Purple** spreads a change of the same size across "
        "the same layer in a random direction. It shows one draw from the controls. **Orange** holds the output "
        "of one neuron at the displayed value while the rest of the controller keeps responding to the body. "
        "L and U count hidden layers and neurons from zero. The ring around a hip or foot marks a body part we measure. "
        "We never move a joint by hand.\n\n"
        "**First edited decision** compares commands while all three bodies still have identical inputs. "
        "We name the motor whose command changed most between orange and teal. Its command ranges from −1 to +1. "
        "The sign gives the direction of the motor drive. The joint may still be moving the other way. "
        "After that first command the bodies can diverge, so later changes include feedback. "
        "Select **Inspect this trial** to see each command and the neuron output before every overwrite. "
        "[How these values were measured](docs/video-evidence.md#what-changed-inside-the-controller)\n\n"
        f"**Before** the edit the three runs coincide. During **Hold** ({WARM * dt:.2f}–{(WARM + HOLD) * dt:.2f} s on the clock), "
        "watch for the orange movement to separate from both controls. At **Release** the unmodified controller takes "
        "over from each new pose. An **Arrived** panel freezes at the first hit. **Window ended** means the robot "
        "ran out of observation time. Playback is at half speed.\n\n"
        "**Read the lower panels together.** On a map, the square is the start and the gold circle is the goal. "
        "On a time plot, the shaded band marks the hold. The gold arrow on the robot follows its torso. "
        "The upper number at right compares orange with teal for this start. The mean below it averages that "
        "difference across the main test. A positive change points in the predicted direction, even for a drop "
        "in height or a loss of progress. Each clip shows a start closest to the median effect. "
        "Select an animation for the full MP4.\n\n"
        "**Which start was filmed?** The middle two effects are equally close to the exact median. "
        "Rounding favored the later start for the rightward shift, torso tilt and hip rotation. "
        "We kept those clips. [Replay the earlier tied starts](docs/video-evidence.md#tied-examples) "
        "specified by the protocols. All starts contribute to the estimates."
    )


def read_clip(row):
    """Read the recorded summary in screen order and verify each arm against its trace."""
    c, clip, slot = row["candidate"], row["clip"], row["slot"]
    with np.load(clip["path"], allow_pickle=False) as data:
        arms = ("original", f"random{slot}", f"full{slot}")
        labels = ("original", f"{slot}_random0", f"{slot}_full")
        names = data["names"].tolist()
        ids = [names.index(k) for k in labels]
        if [bool(data[k + "_hit"]) for k in arms] != clip["arrived"] or [
            WARM + len(data[k + "_actions"]) for k in arms
        ] != clip["decisions"]:
            raise ValueError("Clip outcomes disagree with the recorded trials")
        # A movement's slot in its own study stays fixed when the gallery is reordered.
        if "feature" in c:
            values = data["motion"][ids, c["feature"]]
        else:
            values = data["pose"][ids, slot]
        if not np.isclose(c["sign"] * (values[2] - values[0]), clip["effect"], rtol=0, atol=1e-9):
            raise ValueError("Example no longer matches the original intervention")
        # Stored delay and crouch use negative progress and negative height for selection.
        return -values if c["name"] in ("crouch", "delay") else values


def describe_clip(row):
    """Pair a visual cue with the actual measurements and the end of the shown trial."""
    clip = row["clip"]
    a, b, d = read_clip(row)
    effect = clip["effect"]
    story = {
        "crouch": (
            "Watch the orange legs spread as the torso settles close to the floor. "
            f"Its mean height during the hold is {d:.3f}, compared with {a:.3f} for teal and {b:.3f} for purple. "
            "Purple also makes little progress, yet its torso stays higher on average. The low stance and the delay are different effects."
        ),
        "hip": (
            "Follow the ring at the base of the leg in the overhead view. The orange hip swings toward a negative angle and "
            f"stays there for much of the hold. Its mean angle is {d:.1f}° versus {a:+.1f}° for teal and {b:.1f}° for purple. "
            f"The positive {effect:.1f}° in the score counts how far the angle **decreases** relative to teal."
        ),
        "delay": (
            "Watch the orange dot on the map. Its legs move and its body turns, but the dot barely leaves the start. "
            f"By release, teal has advanced {a:.2f} units along the goal direction, purple {b:.2f} and orange just {d:.3f}. "
            "When the hold ends, orange starts crossing the gap and reaches the goal after teal."
        ),
        "lean": (
            "Follow the gold arrow fixed to the torso. It tilts upward on the orange body and the orange line settles above the other two. "
            f"The body’s X axis averages {d:.1f}° above horizontal, versus {a:.1f}° for teal and {b:.1f}° for purple. "
            "This measures the tilt of the body while its legs can still touch the floor."
        ),
        "left": (
            "Use the graph below the robots. Up on this graph means left of the original direction to the goal. "
            "The orange trace first dips with the others, then crosses above zero. "
            f"At release orange is {d:.2f} units to the left of its starting line while teal is {abs(a):.2f} to the right. "
            f"The gap between them is {effect:.2f} units. Orange turns back toward the same goal."
        ),
        "rotation": (
            "Watch the gold arrows, then compare the paths below. From the start of the hold, teal turns "
            f"{abs(a):.2f}° clockwise and purple turns {abs(b):.2f}° clockwise. Orange turns {d:.2f}° counterclockwise. "
            f"The displayed {effect:.1f}° is the **difference** between orange and teal. Orange travels less far toward the goal while turning."
        ),
        "sideways": (
            "Imagine facing the gold circle to the right of the map. Your right is now **down** on the screen. "
            f"Orange drifts {abs(d):.2f} units to that side while teal ends the hold {a:.2f} units to the left. "
            "Purple also drifts right, by less. Watch orange curve back toward the circle after release."
        ),
        "foot": (
            "The ring tracks the tip of the same leg even when the torso hides it. That foot rises and falls in each panel. "
            f"Across the hold the marked foot averages {d:.3f} units above the floor for orange, {a:.3f} for teal and {b:.3f} for purple. "
            "Other legs remain available for support. Orange turns and misses the target within this clip."
        ),
        "spring": (
            "Watch the peaks inside the shaded band. The trace tracks the **lowest** part of the entire robot at each instant. "
            f"The highest such gap is {d:.3f} for orange, {a:.3f} for teal and {b:.3f} for purple. "
            "Orange reaches the goal first in this clip, but that tells us about travel time. The test asked whether the whole body cleared the floor by more."
        ),
        "inversion": (
            "The bodies rock as the legs move. A line would jump from zero to one if the torso tipped far enough that its up axis pointed below horizontal. "
            "All three traces overlap at zero here. No robot flips in this example. The negative mean below the example reflects other starts where the original spent more time inverted."
        ),
    }[row["name"]]
    results = [
        f"{color} {'' if hit else 'no arrival by '}{n * seconds(clip):.2f} s"
        for color, n, hit in zip(
            ("teal", "purple", "orange"), clip["decisions"], clip["arrived"], strict=True
        )
    ]
    if "signals" in clip:
        story += "\n\n" + first_command(clip["signals"])
    if "release" in clip:
        story += "\n\n" + after_release(clip)
    return story + "\n\n**Time to goal** · " + " · ".join(results)
