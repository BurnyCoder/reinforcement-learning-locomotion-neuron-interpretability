"""Print and online captions for all new Ant films, including null results."""

from .hold_gallery import RAW, SITE
from .holds import unit
from .posture import label, level
from .posture_film import annotated_value

CAPTION = {
    "left": "The initial goal is to the right in every camera. Follow the leftward coordinate in the trace below.",
    "foot": "The ring marks the distal tip, including when it passes behind the body. Compare the height of that foot with the whole-body clearance test.",
    "crouch": "The trace follows the torso center. Positive change here means the body rode lower during the hold.",
    "lean": "The trace measures elevation of the indicated body axis, averaged over the hold. The gold arrow follows the torso.",
    "spring": "The peak is measured at the lowest surface of the entire robot. Higher foot clearance by itself would not show the body leaving the ground.",
    "hip": "The ring tracks the joint, even when hidden. The trace shows its angle. A positive effect here means the angle became more negative. The torso also dropped.",
    "inversion": "The trace equals one only when the torso points its local up axis below horizontal. This is a test of loss of balance.",
}


def outcome(row):
    """Distinguish a failed quantitative test from a missing experiment."""
    return "Passed" if row["passed"] else "Did not pass"


def gallery(data):
    """All motion is inline. Place passing comparisons first in fixed protocol order."""
    test, extra = data["replicate"], data["bearings"]
    n = len(test["outcomes"])
    passed = sum(r["passed"] for r in test["outcomes"])
    lines = [
        "## More Ant neurons in motion",
        (
            f"**{passed} of {n} additional neurons met all their criteria** on {test['n']} fresh starts near the original heading. "
            f"The [interactive videos and plots]({SITE}#posture) also show {extra['n']} starts with targets around the full circle. "
            "Effects can overlap. A changed pose can make the task harder."
        ),
        (
            "Every clip compares the **original** in teal, the **first matched random direction** in purple and **one held neuron** in orange. "
            "The line plot follows the real poses through the hold and recovery at half speed. The activation level is marked above when it is twice the observed maximum. "
            "Each film uses the start closest to the median signed change. Select any animation for its full-resolution MP4."
        ),
        (
            "The table gives paired means and 95% intervals. Positive values follow the tested direction. "
            "Angles use degrees, inverted time uses percentage points (pp), and the other measures use simulator distance units. "
            "The decision also uses simultaneous lower bounds against both control groups and the applicable stability criterion."
        ),
    ]
    if reel := data.get("highlights"):
        lines.insert(
            1,
            f"**[Play all {len(reel['chapters'])} replicated edits in one video · "
            f"{reel['seconds']:.1f} seconds]({SITE}{reel['file']})** · "
            "[Chapter times and frame verification](results/ant-posture/highlights.json)\n\n"
            "The video starts with the new results, then shows the earlier rightward shift, "
            "torso rotation and slowdown. All the individual videos follow, including both failed tests.",
        )
    table = [
        "| Movement | Neuron | Hold level | Narrow sector | Full circle | Decision |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    entries = list(zip(test["outcomes"], extra["outcomes"], data["movies"], strict=True))
    for row, g, _ in entries:
        c = row["candidate"]
        cells = []
        for r in (row, g):
            t = r["tests"][0]
            vals = [annotated_value(x, c) for x in [t["mean"], *t["ci"]]]
            cells.append(f"{vals[0]} [{vals[1]}, {vals[2]}]")
        table.append(
            f"| {label(c)} | {unit(c)} | {level(c)} | {cells[0]} | {cells[1]} | {outcome(row)} |"
        )
    lines.append("\n".join(table))
    for row, _, clip in sorted(entries, key=lambda x: not x[0]["passed"]):
        c = row["candidate"]
        warning = (
            " **Above the observed range at twice the maximum.**"
            if c["above"]
            else (" **Below the observed range.**" if c["below"] else "")
        )
        title = f"{unit(c)} · {label(c)}"
        video = f"{SITE}{clip['name']}.mp4"
        lines.extend(
            [
                f"### {title}",
                (
                    f"**{outcome(row)}.**{warning} {CAPTION[c['name']]} "
                    f"[MP4]({video}) · [Start {clip['start']:03d}]({clip['path']})"
                ),
                f"[![{title}. Original, matched random change and held neuron with measured trajectories.](docs/{clip['name']}.gif)]({video})",
            ]
        )
    lines.append(
        "[Protocol](reports/ant-posture-protocol.md) · [Cross-effects and controls](reports/experiments/ant-posture/experiment.md) · "
        "[Audit](reports/reviews/23-ant-posture.md) · [Regenerate the films](docs/ant-posture.md)"
    )
    return "\n\n".join(lines)


def illustrations(r, data):
    """Use the verified release frames and direct evidence links in the paper and report."""
    r.md.append("### Additional single-unit examples")
    r.typ.append("#pagebreak()\n== Additional single-unit examples")
    if reel := data.get("highlights"):
        url = SITE + reel["file"]
        title = f"All {len(reel['chapters'])} passing interventions across both studies, in one chaptered movie"
        r.md.append(f"[{title}]({url})")
        r.typ.append(f'#link("{url}")[{title}]')
    for row, clip in zip(data["replicate"]["outcomes"], data["movies"], strict=True):
        c = row["candidate"]
        text = (
            f"{unit(c)} · {label(c)} · {outcome(row)}. Start {clip['start']:03d}, at release. "
            f"Left to right, original, first matched direction and edit at {level(c)}. "
            f"{CAPTION[c['name']]}"
        )
        video = SITE + clip["name"] + ".mp4"
        raw = RAW + clip["path"]
        image = clip["name"] + ".png"
        r.md.append(f"[![{text}]({SITE}{image})]({video})\n\n[Movie]({video}) · [Poses]({raw})")
        r.typ.append(
            f'#figure(image("../docs/{image}", width: 90%), caption: [{text} #link("{video}")[Movie] · #link("{raw}")[Poses]])'
        )
