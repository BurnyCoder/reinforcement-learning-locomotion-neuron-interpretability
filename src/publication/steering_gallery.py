"""Sort illustrations by the evidence for the stated movement, after the experiments.

This is a display convention, not a pooled statistic or a new decision rule. Keep
the original randomized comparisons, median-nearest examples and study order in
the published raw results. See docs/video-evidence.md for tie breaking.
"""

from .car_control import showcase as car_showcase
from .clip_notes import describe_clip, foot_cases, guide, seconds
from .hold_gallery import SITE
from .holds import heading, unit
from .posture import label, level
from .posture_film import annotated_value

# The same stability target was used in both narrowly directed Ant experiments.
STABLE = 0.90
TIERS = (
    "Strongest support across target directions",
    "Effects that persisted with a caveat",
    "Uncertain beyond the tested sector",
    "Exploratory evidence from MountainCar",
    "Movements that failed their tests",
)
TITLES = {
    "lean": "Torso tilt",
    "hip": "Hip 1 rotated toward negative angles",
    "delay": "Less forward progress",
}


def evidence_key(row):
    """Prioritize controlled replication, then breadth and support, with no unit mixing."""
    tier = 4
    if row["passed"]:
        low = row["broad"]["ci"][0]
        if low <= 0:
            tier = 2
        elif low <= row["cutoff"] or row["broad_stable"] < STABLE or row["extrapolated"]:
            tier = 1
        else:
            tier = 0
    # Stable sort leaves exact ties in study order. No preference for video appearance.
    return tier, row["extrapolated"], -row["narrow"]["positive"]


def ordered(holds, posture):
    """Adapt both original protocols to the same fields, leaving the raw records in place."""
    rows = []
    for study, old in ((holds, True), (posture, False)):
        if not study:
            continue
        for slot, (rep, circ, clip) in enumerate(
            zip(
                study["replicate"]["outcomes"],
                study["bearings"]["outcomes"],
                study["movies"],
                strict=True,
            )
        ):
            c = rep["candidate"]
            if (
                circ["candidate"]["index"] != c["index"]
                or clip["index"] != c["index"]
                or clip["name"] != "ant-" + c["name"]
            ):
                raise ValueError("Video and estimate are for different neurons")
            row = {
                "slot": slot,
                "candidate": c,
                "name": c["name"],
                "clip": clip,
                "timing": study.get("timing", {}).get(clip["name"]),
                "passed": rep["passed"],
                "title": TITLES.get(c["name"], heading(c) if old else label(c)),
                "source": "films" if old else "posture",
                "level": f"{c['value']:.3f}" if old else level(c),
                "narrow": rep["contrasts"]["original"] if old else rep["tests"][0],
                "broad": circ["arms"]["full"]["effect"] if old else circ["tests"][0],
                "cutoff": rep["margin"] if old else rep["tests"][0]["threshold"],
                "broad_stable": circ["arms"]["full"]["stable"],
                "arrival": rep["arms"]["full"]["arrival"],
                "baseline": rep["arms"]["original"]["arrival"],
                "extrapolated": bool(c.get("above") or c.get("below") or c.get("below_minimum")),
            }
            row["tier"] = evidence_key(row)[0]
            rows.append(row)
    if len({r["candidate"]["index"] for r in rows}) != len(rows):
        raise ValueError("Duplicate neuron")
    return sorted(rows, key=evidence_key)


def fmt(value, c):
    """Preserve signed units, angles and percentages from both studies."""
    if c["name"] == "rotation":
        return f"{value:+.1f}°".replace("-", "−")
    return annotated_value(value, c)


def interval(effect, c):
    mean, lo, hi = [fmt(v, c) for v in (effect["mean"], *effect["ci"])]
    return f"{mean} [{lo}, {hi}]"


def support(row):
    """Give the observable reason for the placement beside each film."""
    tier = row["tier"]
    primary, broad = row["narrow"], row["broad"]
    c = row["candidate"]
    if tier == 4:
        return (
            "The estimated change was in the opposite direction."
            if primary["ci"][1] < 0
            else "The interval includes zero. We did not establish the proposed increase."
        )
    if tier == 2:
        reason = "The average across the full circle was uncertain."
    elif tier == 1:
        reason = f"The full-circle mean stayed positive at {fmt(broad['mean'], c)}."
        if row["broad_stable"] < STABLE:
            reason += f" Only {row['broad_stable']:.1%} stayed healthy and upright there."
        if broad["ci"][0] <= row["cutoff"]:
            reason += " Its lower bound fell short of the original size requirement."
    else:
        reason = f"The full-circle estimate was {interval(broad, c)}. The entire interval exceeds the original size requirement."
    return f"The effect had the predicted sign on {primary['positive']:.1%} of paired starts in the main test. {reason}"


def gallery(holds, posture, car=None, point=None, switch=None, hopper=None, circuit=None):
    """Keep the original videos, the precise estimates and links to both experiments."""
    rows = ordered(holds, posture)
    if not rows:
        return ""
    nrep = {d["replicate"]["n"] for d in (holds, posture) if d}
    ngen = {d["bearings"]["n"] for d in (holds, posture) if d}
    if len(nrep) != 1 or len(ngen) != 1:
        raise ValueError("Report each study's sample size separately")
    lines = [
        '<a id="more-ant-neurons-in-motion"></a>\n<a id="watch-a-single-neuron-change-the-walk"></a>',
        "## Steering videos by strength of evidence",
    ]
    if reel := (posture or {}).get("highlights"):
        if [x["file"] for x in reel["sources"]] != [
            r["clip"]["name"] + ".mp4" for r in rows if r["passed"]
        ]:
            raise ValueError("Rebuild the combined video in evidence order")
        lines.append(
            f"**[Play all {len(reel['chapters'])} replicated Ant edits in order · {reel['seconds']:.1f} seconds]"
            f"({SITE}{reel['file']}?v={reel['sha256'][:8]})** · [Chapters and frame checks](results/ant-posture/highlights.json)"
        )
    passed = sum(r["passed"] for r in rows)
    lines.extend(
        [
            (
                f"**{passed} of {len(rows)} Ant edits passed** their planned tests against the original controller, matched neurons "
                f"and random directions on {next(iter(nrep))} fresh starts per study. We put the most consistent results first, "
                f"using {next(iter(ngen))} additional starts with goals around the full circle to check how far the effects transfer. "
                "This [post hoc ordering](docs/video-evidence.md) leaves the original tests unchanged."
            ),
            guide(rows),
            (
                f"[Inspect limb and posture trials]({SITE}#posture) · [Inspect path and turning trials]({SITE}#films) · "
                "[Compare all estimates](#ant-evidence-by-neuron)"
            ),
        ]
    )
    timing = holds and posture and holds.get("timing") and posture.get("timing")
    commands = timing and all("signals" in row["clip"] for row in rows)
    release = all("release" in row["clip"] for row in rows)
    if release:
        from .release_notes import clocks

        (markers,) = {clocks(seconds(r["clip"]), r["clip"]) for r in rows}
        lines.append(markers + " [Compare all starts](#what-happens-when-the-edit-ends)")
    if timing:
        motor_link = (
            "[How typical was the first command?](#how-typical-was-the-first-command) · "
            if commands
            else ""
        )
        lines.append(
            f"**[Replay any Ant start in 3D]({SITE}replay.html)** · {motor_link}[How typical was the ending?](#how-typical-was-the-ending) · [How the replays work](docs/replay.md)\n\n"
            "Choose a movement and a start, or select a dot below the replay. The camera opens at release. "
            "Press **Play** to watch from the beginning. Try the side view for height and the overhead view for turning. "
            "The full-circle trials have two panels because they compared only the original and the held neuron."
        )
    table = [
        "| Movement | Neuron | Hold level | Narrow sector | Full circle | Arrived with edit / original |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for tier, heading_text in enumerate(TIERS):
        if hopper and tier == (2 if hopper["tests"][1]["pass"] else 4):
            from .hopper_report import preview as hopper_preview

            lines.append(hopper_preview(hopper))
        if point and tier == (2 if point.get("result", {}).get("pass") else 4):
            from .point_report import preview

            lines.append(preview(point))
        if tier == 3 and circuit and circuit.get("movie"):
            from .ars_report import preview as circuit_preview

            lines.append(circuit_preview(circuit))
        if tier == 3 and car and car.get("clip"):
            lines.extend(
                [
                    "### " + heading_text,
                    "The delay was seen before adding the matched controls. This comparison carries less weight than a fresh, planned replication.",
                    car_showcase(car).replace("### ", "#### ", 1),
                ]
            )
        entries = [r for r in rows if r["tier"] == tier]
        if not entries:
            continue
        lines.append("### " + heading_text)
        for row in entries:
            c, clip = row["candidate"], row["clip"]
            title = f"{unit(c)} · {row['title']}"
            url = SITE + clip["name"] + ".mp4"
            explorer = f"{SITE}?clip={clip['name']}#{row['source']}"
            warning = (
                " **Twice the observed maximum.**"
                if c.get("above")
                else " **Below the observed range.**"
                if row["extrapolated"]
                else ""
            )
            verdict = "Passed" if row["passed"] else "Did not pass"
            lines.extend(
                [
                    f"#### {title}",
                    f"**{verdict}.**{warning} {support(row)}",
                    describe_clip(row),
                    f"[![{title}. Original, matched random change and held neuron on the same Ant start.](docs/{clip['name']}.gif)]({url})",
                    (
                        f"[MP4]({url}) · [Inspect this trial]({explorer}) · [Replay other starts]({SITE}replay.html?clip={clip['name']}) · "
                        f"[Qwen’s examples for {unit(c)}]({SITE}?example=ant-sb3.{c['index']}#rule-fields) · [Recorded start {clip['start']:03d}]({clip['path']})"
                    ),
                ]
            )
            if row["name"] == "foot" and timing:
                lines.append(foot_cases(posture["bearings"], row["slot"]))
                if switch:
                    from .goal_switch import gallery_note

                    lines.append(gallery_note(switch))
            table.append(
                f"| {row['title']} | {unit(c)} | {row['level']} | {interval(row['narrow'], c)} | "
                f"{interval(row['broad'], c)} | {row['arrival']:.1%} / {row['baseline']:.1%} |"
            )
    lines.extend(
        [
            "### Ant evidence by neuron",
            (
                "Paired means and descriptive 95% intervals follow the video order. Positive values indicate the proposed change. "
                "Angles use degrees, inverted time uses percentage points (pp), and other measures use simulator distance units. "
                "Arrivals cover the main test through recovery. Different movements often changed together."
            ),
            "\n".join(table),
            (
                "**Path and turning** · [Design](reports/ant-clamp-protocol.md) · [Controls and uncertainty](reports/experiments/ant-hold/experiment.md) · "
                "[Audit](reports/reviews/18-ant-holds.md) · [Reproduce the videos](docs/ant-holds.md#replay-the-films)"
            ),
            (
                "**Posture and limbs** · [Design](reports/ant-posture-protocol.md) · [Cross-effects and controls](reports/experiments/ant-posture/experiment.md) · "
                "[Audit](reports/reviews/23-ant-posture.md) · [Reproduce the videos](docs/ant-posture.md)"
            ),
        ]
    )
    if commands:
        from .command_strip import caption as motor_caption
        from .command_strip import interpretation as explain_motors

        lines.extend(
            [
                "### How typical was the first command?",
                explain_motors(rows),
                "![Most changed motor at the first edited decision across starts. Outlines mark the motor in each film.](docs/film-commands.svg)",
                motor_caption()
                + " [Calculation and checks](docs/video-evidence.md#what-changed-inside-the-controller)",
            ]
        )
    if release:
        from .heldout import Results
        from .release_notes import paper

        report = Results()
        paper(report, rows)
        report.md[0] = "#" + report.md[0]
        report.md[-1] = report.md[-1].replace("../docs/", "docs/")
        lines.extend(report.md)
    if timing:
        from .film_arrivals import caption, interpretation

        lines.extend(
            [
                "### How typical was the ending?",
                interpretation(rows),
                "![Cumulative goal arrivals for every Ant film in evidence order, with time to 50% arrival](docs/film-arrivals.svg)",
                caption() + " [Calculation and checks](docs/video-evidence.md#time-to-goal)",
            ]
        )
    return "\n\n".join(lines)
