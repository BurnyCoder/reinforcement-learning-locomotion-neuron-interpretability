"""Build the manuscript opening and paired pilot examples from archived evidence.

The introduction is always regenerated. Display rates are checked against the
same-start raw arm records, including time-zero hits.
"""

from xml.etree import ElementTree as ET

from locomotion.runtime import read

from .heldout import criterion

LABELS = {
    "actor": "Original actor",
    "shuffled": "Shuffled goal",
    "random": "Random actions",
    "zero": "Zero actions",
}


def trials(folder, pilot):
    """Match reset seeds and scoring targets across conditions, then check every rate."""
    rows = {key: [] for key in LABELS}
    for i in range(pilot["starts"]):
        keys = set()
        for arm in LABELS:
            record = read(folder / f"{i:04d}-{arm}.json")
            if (record["arm"], record["start_id"]) != (arm, i):
                raise ValueError(f"Incorrect trial ID at {i}")
            keys.add((record["body_seed"], record["goal_seed"], record["start_distance"]))
            immediate = record["steps"] == 0
            if immediate != (record["start_distance"] <= 0.20) or (immediate and not record["hit"]):
                raise ValueError(f"Time-zero arrival mismatch at {i}")
            rows[arm].append("inside" if immediate else "hit" if record["hit"] else "miss")
        if len(keys) != 1:
            raise ValueError(f"Different initial states in comparison {i}")
    for arm, states in rows.items():
        rate = (len(states) - states.count("miss")) / len(states)
        if states.count("inside") != pilot["time_zero"] or rate != pilot["success"][arm]:
            raise ValueError(f"Pilot arrival mismatch for {arm}")
    return rows


def chart(rows):
    """Render a vector matrix. Shapes as well as color distinguish outcomes."""
    n = len(rows["actor"])
    ink, teal, clay = "#102f35", "#007464", "#a13e12"
    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": "1080",
            "height": "244",
            "viewBox": "0 0 1080 244",
            "role": "img",
            "aria-labelledby": "title",
        },
    )
    ET.SubElement(
        root, "title", id="title"
    ).text = f"Pilot arrivals in all {n} starts and four conditions"
    ET.SubElement(root, "rect", width="1080", height="244", fill="#f3f6f4", rx="14")

    def text(x, y, label, bold=False, size=20):
        element = ET.SubElement(root, "text", x=str(x), y=str(y), fill=ink)
        element.set("font-family", "Arial, sans-serif")
        element.set("font-weight", "bold" if bold else "normal")
        element.set("font-size", str(size))
        element.text = label

    def symbol(parent, x, y, state):
        if state == "hit":
            ET.SubElement(parent, "circle", cx=str(x), cy=str(y), r="8", fill=teal)
        elif state == "miss":
            ET.SubElement(
                parent,
                "rect",
                x=str(x - 6),
                y=str(y - 2),
                width="12",
                height="4",
                fill="#72888a",
                rx="2",
            )
        else:
            ET.SubElement(parent, "path", d=f"M{x},{y - 10} l10,10 -10,10 -10,-10 z", fill=clay)

    text(22, 31, "GoalReachAnt   /   Pilot", True, 22)
    for x, label, state in (
        (399, "Arrived", "hit"),
        (552, "Timeout", "miss"),
        (703, "Inside at reset", "inside"),
    ):
        symbol(root, x, 25, state)
        text(x + 17, 31, label)
    text(965, 31, "Hits", True)
    for i, (arm, label) in enumerate(LABELS.items()):
        y = 73 + i * 38
        text(22, y + 7, label, True)
        states = rows[arm]
        for j, state in enumerate(states):
            cell = ET.SubElement(root, "g", {"data-result": state})
            ET.SubElement(cell, "title").text = f"{label}, start {j}, {state}"
            symbol(cell, 195 + int(748 * (j + 0.5) / n), y, state)
        text(965, y + 7, f"{n - states.count('miss')} / {n}", True)
    for j in range(0, n, 4):
        x = 195 + int(748 * (j + 0.5) / n)
        text(x - 5 if j < 10 else x - 10, 230, str(j), size=17)
    text(22, 230, "Start index", size=17)
    return ET.tostring(root, encoding="unicode")


def summary(data):
    """Report each stage only after its complete output is available."""
    sentences = []
    test = data.get("test", {})
    if test.get("complete"):
        n = test["starts"]
        hits = [round(n * test["success"][arm]) for arm in ("actor", "shuffled")]
        sentences.append(
            f"On {n} held-out starts, the actor reached {hits[0]} destinations when given the "
            f"correct target and {hits[1]} when following shuffled goals."
        )
    if primary := data.get("rules"):
        verdict, _ = criterion(primary["ci"])
        low, high = primary["ci"]
        sentences.append(
            f"On held-out starts, the advantage of neurons over rotations was {primary['delta']:+.4f} "
            f"in prediction skill (95% interval {low:+.4f} to {high:+.4f}). "
            f"The registered primary prediction was {verdict}."
        )
    else:
        pilot = data.get("pilot", {})
        if pilot.get("complete") and not test.get("complete"):
            n = pilot["starts"]
            successes = [round(n * pilot["success"][arm]) for arm in ("actor", "shuffled")]
            sentences.append(
                f"In an engineering pilot, the actor reached {successes[0]} of {n} destinations "
                f"with the original instructions and {successes[1]} when following shuffled goals."
            )
        sentences.append("The primary comparison awaits the held-out prediction test.")
    if extra := data.get("secondary", {}).get("first_layer_random_relu"):
        delta = extra["delta"]
        comparison = "more" if delta < 0 else "less" if delta > 0 else "as"
        relation = "as" if delta == 0 else "than"
        sentences.append(
            "Trees of the same depth predicted untrained, frequency-matched first-layer features "
            f"{comparison} accurately {relation} learned neurons (learned minus random {delta:+.4f})."
        )
    language = data.get("language", {})
    calibration = data.get("ledger", {}).get("calibration")
    if calibration and not calibration["passed"]:
        sentences.append(
            f"The language reader achieved {calibration['accuracy']['exact']:.1%} on known rules, "
            "failing calibration and leaving the written explanations inconclusive."
        )
    if language.get("complete"):
        native = language["native"]
        if audit := language.get("audit"):
            sentences.append(
                f"For {audit['native']['same_as_absent']:.1%} of native targets, the full sequence "
                "of answers was identical to the one obtained without a description."
            )
        sentences.append(
            f"Assigned descriptions gained {100 * native['gain']:+.2f} percentage points "
            "over shuffled descriptions for native neurons."
        )
    h3 = data.get("steering", {})
    if h3.get("inference_ready"):
        total = len(h3["candidates"])
        passed = sum(c["supported"] for c in h3["candidates"])
        predictive = sum(c["contrasts"]["prediction"]["lower"] > 0 for c in h3["candidates"])
        sentences.append(
            f"Of {total} candidates selected in discovery, {predictive} passed the response-sign "
            f"prediction test and {passed} met all short-swap steering criteria."
        )
    follow = data.get("ledger", {}).get("holds", {})
    if "bearings" in follow:
        rep = follow["replicate"]
        supported = sum(r["passed"] for r in rep["outcomes"])
        sentences.append(
            f"In a separate sustained-intervention study, {supported} of {len(rep['outcomes'])} "
            f"motion effects replicated over {rep['n']} starts with similarly directed goals."
        )
        # A mean over sampled directions cannot establish an effect at every angle.
        clear = [
            row["candidate"]["name"]
            for row in follow["bearings"]["outcomes"]
            if row["arms"]["full"]["effect"]["ci"][0] > 0
        ]
        if clear == ["delay"]:
            sentences.append(
                "Across varied goal directions, only the mean loss of progress along the initial "
                "goal direction had an interval wholly above zero."
            )
    if "circuit" in (d := data.get("ledger", {}).get("ars_circuit", {})):
        test = d["circuit"]
        row = test[d["choice"]]
        sentences.append(
            f"A {row['cost']['paths']}-rule replacement for the shallow MountainCar reached the flag on "
            f"{row['hits']} of {row['starts']} new starts. Suppression added an average of "
            f"{row['delay']['mean']:.1f} decisions until arrival or the time limit in the replacement and "
            f"{test['original']['delay']['mean']:.1f} in the original."
        )
    return " ".join(sentences)


def render(base, root, data):
    """Create the version-specific Typst fragment without network or policy calls."""
    from .compare_plot import policy_chart
    from .records import notebooks

    if studies := data.get("field_checks"):
        from .field_examples import export as export_examples

        note = export_examples(base, studies)
        if switch := data.get("goal_switch"):
            switch["prompt_note"] = note
    notebooks(base, data)
    if circuit := data.get("ledger", {}).get("ars_circuit"):
        from .ars_plot import figure as circuit_plot

        (base / "docs/ars-circuit.svg").write_text(
            circuit_plot(circuit), encoding="utf-8", newline="\n"
        )
        if circuit.get("movie"):
            from .circuit_replay import export as export_circuit

            export_circuit(root.parent / "ars-circuit", base / "docs")
    if (hopper := data.get("activity_sampling", {}).get("hopper")) and "timing" in hopper["splits"][
        "test"
    ]:
        from .activity_plot import figure as timing_plot

        (base / "docs/hopper-activity.svg").write_text(
            timing_plot(hopper), encoding="utf-8", newline="\n"
        )
    if picture := policy_chart(data):
        (base / "docs/policies.svg").write_text(picture, encoding="utf-8", newline="\n")
    if (h := data.get("ledger", {}).get("holds")) and h.get("effects"):
        from .hold_plot import scatter

        (base / "docs/ant-bearings.svg").write_text(scatter(h), encoding="utf-8", newline="\n")
        posture = data["ledger"].get("posture", {})
        if h.get("timing") and posture.get("timing"):
            from .arrival_strip import figure
            from .release_plot import figure as release_plot
            from .replay import export
            from .steering_gallery import ordered

            export(base, h, posture)
            if switch := data.get("goal_switch"):
                from .goal_pose import export as export_goal

                export_goal(base, switch)
            from .command_strip import figure as commands

            rows = ordered(h, posture)
            (base / "docs/film-arrivals.svg").write_text(figure(rows), encoding="utf-8", newline="\n")
            (base / "docs/film-commands.svg").write_text(commands(rows), encoding="utf-8", newline="\n")
            (base / "docs/film-release.svg").write_text(
                release_plot(rows), encoding="utf-8", newline="\n"
            )
    if panel := data.get("language", {}).get("panel"):
        from .reader_display import pattern_chart

        (base / "docs/reader-patterns.svg").write_text(
            pattern_chart(panel), encoding="utf-8", newline="\n"
        )
    if check := data.get("rules", {}).get("reproduction"):
        from .effects import primary_chart

        (base / "docs/rule-effects.svg").write_text(
            primary_chart(check), encoding="utf-8", newline="\n"
        )
        if secondary := data.get("secondary"):
            from .effects import plot

            control = secondary["first_layer_random_relu"]
            contrasts = [
                ("Rotated", *check["layers"][0]),
                ("Random ReLU", control["delta"], *control["ci"]),
            ]
            chart_text = plot(
                "First layer   /   learned skill minus each control", contrasts, highlight=False
            )
            (base / "docs/feature-controls.svg").write_text(chart_text, encoding="utf-8", newline="\n")
    if data.get("steering", {}).get("audit", {}).get("verified") and data["steering"]["candidates"]:
        from .steering_display import control_plot

        (base / "docs/steering-effects.svg").write_text(
            control_plot(data["steering"]["candidates"]), encoding="utf-8", newline="\n"
        )
    if audit := data.get("test", {}).get("audit"):
        from .competence import arrival_chart

        (base / "docs/first-hits.svg").write_text(arrival_chart(audit), encoding="utf-8", newline="\n")
    source = f"#let measured = [{summary(data)}]\n"
    if data.get("pilot", {}).get("complete"):
        rows = trials(root / "pilot/trips", data["pilot"])
        (base / "docs/paired-pilot.svg").write_text(chart(rows), encoding="utf-8", newline="\n")
        source += '#let arrivals = image("../docs/paired-pilot.svg", width: 100%)\n'
    else:
        source += "#let arrivals = none\n"
    (base / "reports/opening.typ").write_text(source, encoding="utf-8", newline="\n")
