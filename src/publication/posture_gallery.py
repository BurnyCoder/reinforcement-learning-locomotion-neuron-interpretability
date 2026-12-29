"""Print and online captions for all new Ant films, including null results."""

from .hold_gallery import RAW, SITE
from .holds import unit
from .posture import label, level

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
