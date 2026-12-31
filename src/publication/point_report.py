"""Link every PointMass hold estimate to a completed independent verification."""

from collections import defaultdict

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .hold_gallery import RAW, SITE
from .holds import unit


def load_point(root, *, media=True):
    """Show only fully audited phases and check record digests while rebuilding the paper."""
    from .ledger import machine, samples

    data = {}
    for phase in ("pilot", "screen", "replicate"):
        audit = root / "audit" / f"{phase}.json"
        if not audit.exists():
            break
        check = read(audit)
        path = root / phase / "summary.json"
        summary = read(path)
        if not (
            summary["complete"]
            and check["verified"]
            and check["source"] == fingerprint(path)
            and summary["phase"] == check["phase"] == phase
        ):
            raise ValueError(f"Stale {phase} audit")
        if any(fingerprint(path.parent / p) != h for p, h in summary["hashes"].items()):
            raise ValueError(f"Altered PointMass {phase} evidence")
        if phase != "pilot":
            locked = root / "freeze.json"
            if fingerprint(locked) != check["selection"] or read(locked)["source"] != summary["source"]:
                raise ValueError("Mismatched PointMass selection")
            data["choices"] = read(locked)["candidates"]
            if phase == "replicate":
                data["result"] = summary["result"]
        data[phase] = check
    if data:
        groups = defaultdict(list)
        for row in samples(root):
            groups[row["run"]].append(row)
        data["machine"] = {phase: machine(rows) for phase, rows in groups.items()}
    if media and (root / "movie.json").is_file():
        from .point_movie import validate

        data["clip"] = validate(root, data)
    return data


def describe(r, data):
    """Report movement separately from task success and effect direction separately from size."""
    title = "Changing the direction of PointMass motion"
    r.md.append("## " + title)
    r.typ.append("#pagebreak()\n= " + title)
    p = data["pilot"]
    r.text(
        "The trained controller tries to stay near the origin. A large displacement can show causal influence "
        "while harming task performance. We let the controller run for 250 decisions and hold one rectified "
        "output at its sampled discovery maximum for 80 decisions. The screen stops there. Replication includes "
        "120 further decisions without the intervention. Each decision spans 0.02 simulated seconds. "
        f"On {p['starts']} new pilot starts, restoration and reinsertion at both layers matched the original "
        f"states and actions exactly across {p['actions']:,} commands including the unmodified arms."
    )
    if not (screen := data.get("screen")):
        return
    r.text(
        f"The screen examined {screen['units']} units on {screen['starts']} further starts. We ranked "
        "nonconstant units by the length of the average shift from the unedited position minus the root mean "
        "square distance to that average. The next direction must be at least a right angle from the first. "
        "The table gives screen means and the frozen direction of projection. Selection can inflate both "
        "effect sizes and separation."
    )
    choices = data["choices"]
    if choices:
        r.table(
            ["Unit", "Held value", "Shift x", "Shift y", "Axis x", "Axis y", "Score"],
            [
                [
                    unit(c),
                    f"{c['level']:.4f}",
                    *[f"{v:+.5f}" for v in [*c["mean"], *c["direction"], c["score"]]],
                ]
                for c in choices
            ],
        )
    if len(choices) != 2:
        r.text("The screen did not return a pair. The joint hypothesis failed.")
        return
    if not (s := data.get("result")):
        r.text("The choice is frozen. The screen alone supplies no replication evidence.")
        return
    names = [unit(c) for c in choices]

    def label(k):
        if k == "angle":
            return "Separation (deg)"
        if k == "original":
            return "Original"
        j, arm = k.split("-")
        return names[int(j)] + " " + arm

    decision = "passed" if s["pass"] else "failed"
    r.text(
        f"The joint directional test {decision} on {s['n']} further paired starts. Project both shifts onto "
        "their respective frozen axes. Compare the angle between the two average displacement vectors. "
        "Each lower bound must exceed its cutoff. The one-sided tail is 0.05 divided by the number of tests. "
        "We resample whole resets together for all contrasts in 10,000 draws. The two-sided 95% intervals are descriptive."
    )
    r.table(
        ["Contrast", "Mean", "95% low", "95% high", "Lower bound", "Cutoff", "Passed"],
        [
            [
                label(t["label"]),
                *[f"{v:.5f}" for v in [t["mean"], *t["ci"], t["lower"], t["threshold"]]],
                "Yes" if t["passed"] else "No",
            ]
            for t in s["tests"]
        ],
    )
    r.text(
        f"At the start of the hold {s['initial_in']:.1%} were within the target radius. Release and recovery "
        "give the percentage inside at those two instants. Distances are mean unsigned offsets from matched unedited "
        "positions. Outside counts the fraction of decisions during the hold with any hidden coordinate beyond its "
        "discovery range. Each control pools eight draws per start. The largest error in edit length was "
        f"{s['max_norm_error']:.3g}."
    )
    r.table(
        ["Arm", "Release", "Recovery", "Offset", "Residual", "Outside"],
        [
            [
                label(k),
                f"{a['at']:.1%}",
                f"{a['after']:.1%}",
                f"{a['release_distance']:.5f}",
                f"{a['residual']:.5f}",
                f"{a['outside']:.1%}",
            ]
            for k, a in s["arms"].items()
        ],
    )
    r.text(
        "These estimates condition on one controller and on the states reached after the initial approach. "
        "Convergence toward a similar state can make different resets yield very similar responses. "
        "The test does not establish a direction code used spontaneously, or transfer to a different target."
    )
    if clip := data.get("clip"):
        video = SITE + clip["name"] + ".mp4"
        image = clip["name"] + ".png"
        caption = (
            f"Start {clip['start']:03d}, at release. The original path is teal, the first matched random "
            "direction purple and the selected unit orange. Gold outlines the goal. The scale is shared. "
            "Most control interventions also took the mass out of the goal. The joint result concerns "
            "the different predicted directions."
        )
        r.md.append(
            f"[![{caption}]({SITE}{image})]({video})\n\n[Movie]({video}) · [Poses]({RAW + clip['path']})"
        )
        r.typ.append(
            f'#figure(image("../docs/{image}",width:96%), caption: [{caption} #link("{video}")[Movie] · #link("{RAW + clip["path"]}")[Poses]])'
        )


def preview(data):
    """Expose the frozen screen and all replicate outcomes without mixing them."""
    lines = [
        "### PointMass · Controlled test at one fixed target",
        (
            "PointMass tries to stay at the center. We hold one neuron at a time and measure where the mass goes. "
            "Moving away can tell us how a motor command changes even when it costs reward."
        ),
    ]
    if choices := data.get("choices"):
        lines.append(
            "The [independent screen check](results/point-hold/audit/screen.json) recovered the frozen candidates "
            + " and ".join(unit(c) for c in choices)
            + "."
        )
    if s := data.get("result"):
        values = [f"{t['mean']:.4f}" for t in s["tests"] if t["label"].endswith("-original")]
        lines.append(
            f"The joint test **{'passed' if s['pass'] else 'failed'}** on {s['n']} new starts. "
            f"Mean shifts along the predicted directions were {' and '.join(values)} distance units. "
            f"The mean displacement vectors were {s['tests'][-1]['mean']:.1f}° apart."
        )
        if clip := data.get("clip"):
            video = SITE + clip["name"] + ".mp4"
            examples = " · ".join(
                f"[Qwen’s examples for {unit(c)}]({SITE}?example=pointmass.{c['index']}#rule-fields)"
                for c in choices
            )
            lines.extend(
                [
                    (
                        "Most controls also moved the mass off target. The evidence concerns **which direction** it moved. "
                        f"Target membership was {s['initial_in']:.0%} before intervention. After release it recovered to "
                        f"{s['arms']['0-hold']['after']:.0%} and {s['arms']['1-hold']['after']:.0%} by the end of the observation window. "
                        "We did not test a different target."
                    ),
                    (
                        "Both panels start with the mass already inside the gold target. "
                        "The teal dot stays near the center. Follow the orange ring in each panel. "
                        "Holding the neuron on the left sends it diagonally up and right. "
                        "With the other neuron held, the ring curves down and finishes to the right of center at release. "
                        "The purple control in that panel travels up and right instead. "
                        "After release, both orange rings return to the same target. The numbers below the plots average many starts."
                    ),
                    f"[![Two PointMass trials. Orange goes up and right in the left plot and curves down in the right plot. Both return to the gold target.](docs/{clip['name']}.gif)]({video})",
                    f"[MP4]({video}) · [Start {clip['start']:03d}]({clip['path']}) · [Explore individual starts and controls]({SITE}#point-movie) · {examples}",
                ]
            )
    else:
        lines.append("Replication is pending. The initial screen selected what to test.")
    lines.append(
        "[Design](reports/point-hold-protocol.md) · [Results and controls](reports/experiments/point-hold/experiment.md) · [Review](reports/reviews/22-point-holds.md)"
    )
    return "\n\n".join(lines)
