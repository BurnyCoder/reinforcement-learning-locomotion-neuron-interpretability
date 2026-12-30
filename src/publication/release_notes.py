"""Describe the actual motion of the filmed bodies as their controllers resume."""

from .film_release import AFTER, RELEASE
from .hold_gallery import SITE

# Report physical coordinates rather than reorienting them to look like test scores.
LABELS = {
    "crouch": "Torso height",
    "hip": "Hip 1 angle",
    "delay": "Forward travel",
    "lean": "Torso tilt",
    "left": "Leftward travel",
    "rotation": "Turn since hold began",
    "sideways": "Leftward travel",
    "foot": "Foot 1 height",
    "spring": "Lowest surface",
    "inversion": "Inverted",
}
ANGLES = {"hip", "lean", "rotation"}


def clocks(dt, clip):
    """Align the simulation and playback clocks using the recorded frame rate."""
    step = clip["frames"] / clip["poses"] / clip["fps"]
    if abs(step - 2 * dt) > 1e-10:
        raise ValueError("Check movie playback rate before labeling release")
    return (
        f"**After release** compares two snapshots. Pause an individual MP4 at **{RELEASE * step:.2f} s** "
        f"and **{AFTER * step:.2f} s**. Its clock shows {RELEASE * dt:.2f} and {AFTER * dt:.2f} seconds. "
        f"Between them the original controller makes {AFTER - RELEASE} decisions from each body’s new pose. "
        f"Or select **Replay other starts** and switch between **Release** and **+{(AFTER - RELEASE) * dt:.2f} s**. "
        "The numbers for those two instants are separate from the average or peak during the hold."
    )


def caption(clip):
    """One observation per film. A changed sign or missing frame requires editorial review."""
    name = clip["name"].removeprefix("ant-")
    sample = clip["release"]["replicate"][clip["start"]]
    if any(v is None for pair in sample for v in pair):
        raise ValueError("The chosen film has stopped before one of the illustrated frames")
    (t, u), (p, q), (a, b) = sample
    before, after = a - t, b - u
    # Guards keep directional prose consistent if examples are ever regenerated.
    checks = {
        "crouch": before < after < 0 and b > a,
        "hip": a < 0 < b and u < 0 < t,
        "delay": b > a and after < before < 0,
        "lean": a > b > 0 and u < 0,
        "left": before > after > 0 and clip["release"]["summary"]["change"] > 0,
        "rotation": a > 0 > b > u and before > after,
        "sideways": after < before < 0,
        "foot": a > t and b > u and q < p and b > a,
        "spring": a < 0 < b < q and u < 0,
        "inversion": not any((t, u, p, q, a, b)),
    }
    if not checks[name]:
        raise ValueError(f"Revisit the release explanation for {name}")
    message = {
        "crouch": (
            f"Orange rises from {a:.3f} to {b:.3f}. Its torso is still {abs(after):.3f} units below teal’s, "
            f"down from a gap of {abs(before):.3f}."
        ),
        "hip": (
            f"The angles reverse order. Orange swings from {a:+.1f}° to {b:+.1f}° as teal swings from {t:+.1f}° to {u:+.1f}°. "
            f"The orange joint goes from {abs(before):.1f}° below teal to {after:.1f}° above it."
        ),
        "delay": (
            f"Orange moves forward by {b - a:.3f} units, but teal covers {u - t:.3f}. "
            f"The gap initially grows from {abs(before):.2f} to {abs(after):.2f} units."
        ),
        "lean": (
            f"The orange arrow drops from {a:.1f}° to {b:.1f}° above horizontal. "
            f"Teal’s arrow is still pointing slightly down at {u:.1f}°."
        ),
        "left": (
            f"The sideways gap in this clip narrows from {before:.2f} to {after:.2f} units. "
            "Across the matched starts it widens on average."
        ),
        "rotation": (
            f"The orange arrow swings back past its initial heading to {abs(b):.1f}° clockwise. "
            f"Teal is {abs(u):.1f}° clockwise, so the two headings are still {after:.1f}° apart."
        ),
        "sideways": (
            f"The return is gradual. Orange stays to the right of teal and the gap first grows "
            f"from {abs(before):.2f} to {abs(after):.2f} units."
        ),
        "foot": (
            f"Orange and purple look similar at release. The orange tip rises from {a:.3f} to {b:.3f}, "
            f"while purple’s drops from {p:.3f} to {q:.3f}. The teal tip is at {u:.3f} at the second instant."
        ),
        "spring": (
            f"The lowest orange surface moves from {a:.3f} to {b:.3f}. A negative value means slight overlap "
            f"with the simulated floor. Purple is higher at the later instant ({q:.3f})."
        ),
        "inversion": (
            "All three bodies remain right side up at both snapshots. The tilted legs do not indicate a flip."
        ),
    }[name]
    return "**After release.** " + message.replace("-", "−")


def signed(v, name):
    """Angles use degrees, inversion is a probability difference in percentage points."""
    if name == "inversion":
        s = f"{100 * v:+.2f} pp"
    elif name in ANGLES:
        s = f"{v:+.1f}°"
    else:
        s = f"{v:+.3f}"
    return s.replace("-", "−") if v else "0"


def table(rows):
    """Keep film order, including both failed tests and the two lateral interventions."""
    entries = []
    for row in rows:
        c, name = row["candidate"], row["name"]
        d = row["clip"]["release"]["summary"]
        entries.append(
            [
                f"L{c['layer']} U{c['unit']} · {LABELS[name]}",
                f"{d['n']}/{d['total']}",
                *(signed(v, name) for v in d["gap"]),
                signed(d["change"], name),
                " to ".join(signed(v, name) for v in d["ci"]) if d["ci"] else "No variation",
            ]
        )
    return ["Neuron and measure", "Pairs", "Release", "Later", "Change", "95% interval"], entries


def explanation(rows):
    """Distinguish between a persisting gap and a continuing intervention."""
    measures = {row["name"]: row["clip"]["release"]["summary"] for row in rows}
    example = ""
    if "hip" in measures and "delay" in measures:
        if not (
            measures["hip"]["gap"][0] < 0 < measures["hip"]["gap"][1]
            and measures["delay"]["change"] < 0
        ):
            raise ValueError("Revisit the hip reversal and forward lag")
        example = (
            "The average hip angle difference changes sign, while the forward distance gap grows. "
        )
    return example + (
        "Once the hold ends, the same controller sees different poses, speeds and distances to the goal. "
        "These two frames cannot tell us how long a difference lasts or what caused it to persist."
    )


TITLE = "What happens when the edit ends?"
READING = (
    "Each entry compares orange with teal on the same starts. Release and Later give mean orange minus teal, "
    "at release and a quarter-second later in the main test. A negative gap means lower, less forward, farther right or more clockwise "
    "for the corresponding measurement. Height and travel use simulator units. Inversion uses percentage points (pp). "
    "Change is the later gap minus the gap at release."
)
LIMITS = (
    "Only pairs recorded at both times enter either column. A frozen arrival frame supplies no later observation. "
    "The intervals use 10,000 paired bootstrap resamples and describe each change separately. "
    "The comparison was chosen after viewing "
    "the films. It leaves the original tests and ranking unchanged."
)


def paper(r, rows, docs="../docs"):
    """Reuse the gallery values in both the text report and typeset manuscript."""
    r.section(TITLE)
    r.text(READING)
    if {"hip", "left"} <= {row["name"] for row in rows}:
        from .release_plot import description

        link = SITE + "film-release.svg"
        r.md.append(
            f"[![Each dot is a paired start. Gold marks the hip reversal and leftward path shown in the films.]({docs}/film-release.svg)]({link})"
        )
        r.md.append(description() + f" [Open the chart and select a dot to replay its start.]({link})")
        r.typ.append(f'#figure(image("{docs}/film-release.svg",width:100%),caption:[{description()}])')
    r.table(*table(rows))
    r.text(explanation(rows))
    r.text(LIMITS)
    r.md.append(
        f"[How the snapshots were measured]({docs}/video-evidence.md#what-happens-after-release)"
    )
