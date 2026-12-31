"""One source of measured progress for the front page and experiment notebooks.

The editable portions of each notebook stay outside the generated block.
Calls are offline, using the same snapshot as the paper and explorer.
"""

from .heldout import Results
from .transfer_tables import describe


def insert(path, text, before=None, label="run-record"):
    """Update an unambiguous block, preserving any surrounding notes byte for byte."""
    BEGIN, END = f"<!-- {label} -->", f"<!-- end-{label} -->"
    body = path.read_text(encoding="utf-8") if path.exists() else ""
    if (
        body.count(BEGIN) != body.count(END)
        or body.count(BEGIN) > 1
        or (BEGIN in body and body.index(END) < body.index(BEGIN))
    ):
        raise ValueError(f"Ambiguous experiment record in {path}")
    if BEGIN in body:
        prefix, suffix = body.split(BEGIN)[0], body.split(END)[1]
    elif before:
        if body.count(before) != 1:
            raise ValueError(f"Missing or ambiguous insertion point in {path}")
        pos = body.index(before)
        prefix, suffix = body[:pos], "\n\n" + body[pos:]
    else:
        prefix, suffix = (body.rstrip() + "\n\n" if body else ""), "\n"
    new = f"{prefix}{BEGIN}\n{text.strip()}\n{END}{suffix}"
    if new != body:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new, encoding="utf-8", newline="\n")


def remaining(stats, total):
    """Forecast inference time at the most recently measured rates, not total wall time."""
    actors = stats.get("transfer", [])
    writer = 2 * total - stats["writer"]["count"] - sum(a["writer"]["count"] for a in actors)
    reader = 2 * total - stats["judged"] - sum(a["judged"] for a in actors)
    if min(writer, reader) < 0:
        raise ValueError("Archived calls exceed planned targets")
    recent = [stats["writer"], *[a["writer"] for a in actors]]
    panels = [stats["recent_judge"], *[a["timing"] for a in actors]]
    write = next((x["recent_seconds"] for x in reversed(recent) if x.get("recent_seconds")), None)
    judge = next(
        (x["seconds_per_panel"] for x in reversed(panels) if x and x["seconds_per_panel"]), None
    )
    seconds = write * writer + judge * reader if write and judge else None
    return {"writer": writer, "reader": reader, "seconds": seconds, "write": write, "judge": judge}


def _reading(lang, calibration):
    """A failed evaluator stays inconclusive irrespective of the numerical contrast."""
    if not calibration:
        return "—"
    if not calibration["passed"]:
        return "inconclusive"
    return lang["native"]["conclusion"] if lang else "calibrated"


def matrix(data, prefix):
    """Show comparable quantities only. Control panels count separately from hidden sizes."""
    s = data["ledger"]
    rows = []

    def add(key, name, started, phase, width, writer, judged, score, reading):
        tag = f"[{name}]({prefix}{key}/experiment.md)" if started else name
        gap = f"{score['delta']:+.4f}" if score else "—"
        rows.append([tag, phase, f"{width:,}", f"{writer:,}", f"{judged:,}", gap, reading])

    lang = data.get("language", {})
    phase = "Neuron study complete" if s["completed"] else data.get("stage", "Ant study")
    add(
        "ant",
        "GoalReachAnt",
        True,
        phase,
        s["inventory"],
        s["writer"]["count"],
        s["judged"],
        data.get("rules"),
        _reading(lang, s.get("calibration", lang.get("calibration"))),
    )
    for row, detail in zip(s["transfer"], data["transfer"], strict=True):
        if row["key"] != detail["key"]:
            raise ValueError("Changed controller order")
        add(
            row["key"],
            row["name"],
            bool(row["trials"]),
            row["phase"],
            row["n"],
            row["writer"]["count"],
            row["judged"],
            detail.get("primary"),
            _reading(detail.get("language"), row["calibration"]),
        )
    r = Results()
    r.table(["Controller", "Stage", "Neurons", "Qwen", "Gemma", "Tree gap", "Language"], rows)
    panel = ""
    link = {"": "../../", "experiments/": "../", "reports/experiments/": ""}[prefix]
    if any(item.get("primary") for item in data["transfer"]):
        from .compare_plot import CAPTION, overview

        panel = f"\n\n![{CAPTION}]({link}docs/policies.svg)\n\n{CAPTION}"
        summary = Results()
        overview(summary, data)
        if summary.md:
            panel += "\n\n" + "\n\n".join(summary.md)
    if circuit := s.get("ars_circuit"):
        from .ars_plot import CAPTION as circuit_caption
        from .ars_report import brief

        panel += (
            "\n\n### Can three rules drive the car?\n\n"
            + brief(circuit)
            + f" [All versions, controls and interventions]({prefix}ars-circuit/experiment.md)"
            + f"\n\n![{circuit_caption}]({link}docs/ars-circuit.svg)\n\n{circuit_caption}"
        )
    if ant := data.get("activity_sampling", {}).get("ant-sb3"):
        from .activity_report import finding as sampling

        panel += (
            "\n\n**Did we miss any activity?** "
            + sampling(ant)
            + f" [All checked policies and recording counts]({prefix}activity-sampling/experiment.md)"
        )
    hopper = data.get("activity_sampling", {}).get("hopper")
    if hopper and "timing" in hopper["splits"]["test"]:
        from .activity_plot import statement
        from .hold_gallery import SITE

        panel += "\n\n**A burst that the sampling missed.** " + statement(hopper)
        if any(s["key"] == "hopper" for s in data.get("field_checks", [])):
            panel += (
                f" [See the prompt]({SITE}?example=hopper.{hopper['widths'][0] + 172}#rule-fields)."
            )
        panel += f"\n\n![Hopper activity by decision. Orange lines mark the observations kept for the rules.]({link}docs/hopper-activity.svg)"
    if fields := data.get("field_checks"):
        from .field_report import finding

        panel += (
            "\n\n**Which observations did Qwen pick?** "
            + finding(fields)
            + " Here a simple predictor learns the sign from recorded trips. This leaves the original language result unchanged. "
            + f"[Estimates and limitations]({prefix}rule-fields/experiment.md) · "
            + "[Inspect each rule and its fields](https://burnycoder.github.io/reinforcement-learning-locomotion-neuron-interpretability/#rule-fields)"
        )
    return (
        r.md[0]
        + (
            "\n\nQwen counts saved descriptions and Gemma counts completed question panels, including "
            "the rotated controls and failed attempts. The tree gap is test prediction skill for neurons "
            "minus skill for rotations. A dash means no estimate. An inconclusive language result can "
            "follow from reader calibration alone. Completing a test does not imply support for its hypothesis."
        )
        + panel
    )


def learnings(row, detail):
    """Include interpretable failures and uncertainty without equating qualification with a result."""
    trial = row["trials"]
    ref = trial["pilot"]["metrics"]["actor"]["reference"]
    lines = [
        f"# {row['name']} · findings and limits",
        (
            "The [intact pilot](experiment.md) checks numerical agreement on the observations the policy actually visited. "
            f"The policy reference check {'passed' if ref['pass'] else 'failed'}. "
            "The two implementations share the archived preprocessing inputs. Both can therefore agree despite a mistake in those inputs."
        ),
    ]
    if "controls" in trial:
        ctrl = trial["controls"]["contrast"]
        metric = "forward speed" if ctrl["metric"] == "speed" else "arrival frequency"
        lines.append(
            f"The intact policy {'exceeded both controls' if ctrl['pass'] else 'did not exceed both controls'} "
            f"on mean {metric}. The paired intervals in the [results](experiment.md) describe reset uncertainty. "
            "Neither control isolates what changed during training."
        )
    if model := detail.get("primary"):
        low, high = model["ci"]
        outcome = (
            "favored the original units"
            if low > 0
            else "favored rotations"
            if high < 0
            else "included zero"
        )
        lines.append(
            f"The interval for the tree comparison {outcome}. It describes this checkpoint and these rules. "
            "Individual layer effects can differ from their average."
        )
    if c := row.get("calibration"):
        lines.append(
            "The reader passed calibration. Only the blinded comparisons test the actual descriptions."
            if c["passed"]
            else "Gemma failed the known-rule check. A gain or loss on real descriptions cannot validate or discredit Qwen’s account."
        )
    if row["matches"] is not None:
        lines.append(
            f"Paired edits were available on {row['matches']} of {row['budget']} scheduled starts. "
            "This conditions any effect on a return to a similar state. A change to the first motor command "
            "can be corrected on the next step."
        )
        for candidate in detail.get("candidates", []):
            if "effects" not in candidate:
                continue
            effects = candidate["effects"]
            labels = ("swap_projection", "over_random", "over_peers")
            clear = all(effects[k]["ci"] is not None and effects[k]["ci"][0] > 0 for k in labels)
            lines.append(
                f"Layer {candidate['layer']}, unit {candidate['unit']}. "
                + (
                    "The donor projection and both control contrasts had positive lower bounds."
                    if clear
                    else "At least one of the projection or control contrasts lacked a positive lower bound."
                )
                + " These separate intervals are descriptive. Inspect the later physical outcomes before interpreting the command shift."
            )
    return "\n\n".join(lines)


def notebooks(base, data):
    """Only materialize per-policy pages when a full pilot is in the snapshot."""
    reports = base / "reports"
    notebook = reports / "experiments"
    if not data.get("transfer") or not (notebook / "experiments.md").exists():
        return
    insert(base / "README.md", matrix(data, "reports/experiments/"), "## Prior work and replication")
    for detail in data["transfer"]:
        if note := detail.get("precision_note"):
            insert(
                base / "README.md",
                "**What could the PointMass reader see?** " + note
                + " [Check the printed inputs and sensitivity analysis](reports/reviews/reader-evidence.md).",
                "**Can a shorter calculation keep the same behavior?**",
                label="pointmass-precision",
            )
    insert(reports / "runs.md", matrix(data, "experiments/"), "## Milestones and checks")
    insert(notebook / "experiments.md", matrix(data, ""))
    lessons = []
    if circuit := data["ledger"].get("ars_circuit"):
        from .ars_report import describe as explain_circuit
        from .ars_report import lesson

        r = Results()
        explain_circuit(r, circuit, "../../../docs")
        intro = (
            "# Replacing the shallow MountainCar controller\n\n"
            "[Preregistered comparison](../../ars-circuit-protocol.md) · "
            "[Implementation review](../../reviews/37-ars-circuit.md) · "
            "[Reproduction](../../../docs/ars-circuit.md) · "
            "[Frozen choice](../../../results/ars-circuit/freeze.json) · "
            "[All raw evidence](../../../results/ars-circuit/)"
        )
        insert(notebook / "ars-circuit/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        insert(
            notebook / "ars-circuit/learnings.md",
            "# What the smaller controller kept\n\n"
            + lesson(circuit)
            + "\n\n[All comparisons](experiment.md) · "
            "[Why exact reset precision matters](../../reviews/37-ars-circuit.md#first-restart-check-stopped-the-run)",
        )
        lessons.append("- [What the smaller controller kept](ars-circuit/learnings.md)")
    if h := data.get("hopper_hold"):
        from .hopper_report import describe as describe_hopper
        from .hopper_report import interpretation, pulse

        r = Results()
        describe_hopper(r, h)
        intro = (
            "# Hopper from reset to the end of the trip\n\n"
            "[Protocol](../../hopper-hold-protocol.md) · [Raw records](../../../results/hopper-hold/) · "
            "[Reproduction](../../../docs/hopper-holds.md) · [Review](../../reviews/34-hopper-holds.md)"
        )
        insert(
            notebook / "hopper-hold/experiment.md",
            "\n\n".join([intro, *r.md[1:], "![Hopper speed replay](../../../docs/hopper-speed.gif)"]),
        )
        insert(
            notebook / "hopper-hold/learnings.md",
            "\n\n".join([*(interpretation(t) for t in h["tests"]), pulse(h)]),
        )
        lessons.append("- [Whole-trip Hopper controls](hopper-hold/learnings.md)")
    if samples := data.get("activity_sampling"):
        from .activity_report import describe as describe_activity

        r = Results()
        describe_activity(r, samples, "../../../docs")
        intro = (
            "# Activity between sampled frames\n\n"
            "[Interpretation](learnings.md) · [Audit](../../reviews/29-constant-responses.md) · "
            "[Per-neuron observations](../../../results/activity-sampling/) · [Reproduction](../../../docs/activity-sampling.md)"
        )
        insert(notebook / "activity-sampling/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [Activity between sampled frames](activity-sampling/learnings.md)")
    if fields := data.get("field_checks"):
        from .field_report import describe as describe_fields

        r = Results()
        describe_fields(r, fields)
        intro = (
            "# Qwen and the choice of observations\n\n"
            "[Design](../../field-protocol.md) · [Raw records](../../../results/rule-fields/) · "
            "[Reproduction](../../../docs/rule-fields.md) · [Interpretation](learnings.md)"
        )
        insert(notebook / "rule-fields/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [Predictive information in Qwen’s selected fields](rule-fields/learnings.md)")
    if point := data["ledger"].get("point_hold"):
        from .point_report import describe as describe_point

        r = Results()
        describe_point(r, point)
        intro = (
            "# PointMass direction tests\n\n"
            "[Protocol](../../point-hold-protocol.md) · [Raw records](../../../results/point-hold/) · "
            "[Review](../../reviews/22-point-holds.md) · [Reproduction](../../../docs/point-holds.md)"
        )
        insert(notebook / "point-hold/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [PointMass direction tests](point-hold/learnings.md)")
    if car := data["ledger"].get("car_hold"):
        from .car_control import describe as describe_car

        r = Results()
        describe_car(r, car)
        intro = (
            "# MountainCar ARS · sustained interventions\n\n"
            "[Protocol](../../car-hold-protocol.md) · [Raw records](../../../results/car-hold/) · "
            "[Review](../../reviews/20-car-hold.md)"
        )
        insert(notebook / "car-hold/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [MountainCar sustained interventions](car-hold/learnings.md)")
    if holds := data["ledger"].get("holds"):
        from .holds import summary

        r = Results()
        summary(r, holds)
        intro = (
            "# Ant · sustained single-unit interventions\n\n"
            "[Protocol](../../ant-clamp-protocol.md) · [Raw records](../../../results/ant-hold/) · "
            "[Reproduction](../../../docs/ant-holds.md) · [Review](../../reviews/17-ant-clamp-design.md)"
        )
        insert(notebook / "ant-hold/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [Ant sustained interventions](ant-hold/learnings.md)")
    if posture := data["ledger"].get("posture"):
        from .posture import summary as posture_summary

        r = Results()
        posture_summary(r, posture)
        intro = (
            "# Ant posture and leg motion\n\n"
            "[Protocol](../../ant-posture-protocol.md) · [Raw records](../../../results/ant-posture/) · "
            "[Reproduction](../../../docs/ant-posture.md) · [Review](../../reviews/23-ant-posture.md)"
        )
        insert(notebook / "ant-posture/experiment.md", "\n\n".join([intro, *r.md[1:]]))
        lessons.append("- [Ant posture and leg motion](ant-posture/learnings.md)")
    if holds and holds.get("movies") and holds.get("bearings"):
        from .steering_gallery import gallery, ordered

        newer = posture if posture and posture.get("movies") and posture.get("bearings") else None
        if newer and all("release" in c for c in holds["movies"] + newer["movies"]):
            from .release_notes import paper as compare_release

            r = Results()
            compare_release(r, ordered(holds, newer), "../../../docs")
            intro = (
                "# What happens after the Ant edit ends?\n\n"
                "[Video guide](../../../README.md#how-to-watch-the-ant-clips) · [Path records](../../../results/ant-hold/replicate/) · "
                "[Posture records](../../../results/ant-posture/replicate/) · [Independent check](../../reviews/38-ant-release.md) · "
                "[Lessons](learnings.md)"
            )
            insert(notebook / "film-release/experiment.md", "\n\n".join([intro, *r.md[1:]]))
            lessons.append("- [Ant poses after release](film-release/learnings.md)")
        insert(
            base / "README.md",
            gallery(
                holds,
                newer,
                car,
                point,
                data.get("goal_switch"),
                data.get("hopper_hold"),
                data["ledger"].get("ars_circuit"),
            ),
            "**Short rules worked better",
            label="posture-films",
        )
    if switch := data.get("goal_switch"):
        from .goal_switch import finding as goal_finding
        from .goal_switch import report as switch_report

        r = Results()
        switch_report(r, switch, details=True)
        insert(notebook / "foot-goal/experiment.md", "\n\n".join(r.md))
        insert(notebook / "foot-goal/learnings.md", goal_finding(switch))
    for row, detail in zip(data["ledger"]["transfer"], data["transfer"], strict=True):
        if not row["trials"]:
            continue
        key, name = row["key"], row["name"]
        r = Results()
        describe(r, row, detail)
        model = f"https://huggingface.co/{row['model']}/tree/{row['revision']}"
        header = (
            f"# {name} · {row['phase']}\n\n[Checkpoint]({model}) · [Raw records](../../../results/transfer/{key}/) · "
            "[Protocol and design choices](../../transfer-protocol.md) · [Resource use](../../progress.md) · [Interpretation](learnings.md)"
        )
        insert(notebook / key / "experiment.md", "\n\n".join([header, *r.md[1:]]))
        insert(notebook / key / "learnings.md", learnings(row, detail))
        lessons.append(f"- [{name}]({key}/learnings.md)")
    if lessons:
        insert(notebook / "learnings.md", "\n".join(lessons))
