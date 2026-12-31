"""Report H4a directly from the selected version, physical replay checks and held-out lock."""

from locomotion.runtime import read

from .ars_plot import CAPTION
from .circuit_checks import confirm_selection, content


def assemble(root):
    """Assessment stays absent until its replay passes. Incomplete panels never count."""
    if not (root / "audit/validation.json").exists():
        return {}
    from .ledger import machine, samples

    lock = read(root / "freeze.json")
    phases = ["validation"]
    if (root / "audit/circuit.json").exists():
        phases.append("circuit")
    d = {k: lock[k] for k in ("choice", "best_partial", "best_reconstruction", "rules", "configs")}
    d["digest"] = content(root / "freeze.json")
    d["audit"] = {}
    d["paths"] = {}
    d["suffix"] = {}
    for rel, sha in lock["evidence"].items():
        if content(root.parent.parent / rel) != sha:
            raise ValueError(f"Changed validation artifact {rel}")
    for s in phases:
        a = read(root / "audit" / (s + ".json"))
        if any(content(root / s / f) != sha for f, sha in a["files"].items()):
            raise ValueError("Changed file after independent replay")
        d["audit"][s] = {k: v for k, v in a.items() if k != "files"}
        d["paths"][s] = read(root / s / "paths.json")
        raw = read(root / s / "summary.json")
        if s == "circuit":
            if raw["choice"] != d["choice"] or raw["lock"] != d["digest"]:
                raise ValueError("Unexpected frozen candidate")
            d["passed"] = raw["passed"]
            raw = raw["results"]
        else:
            confirm_selection(raw, d["choice"])
        d[s] = raw
        trials = read(root / s / "trials.json")
        d["suffix"][s] = {}
        for name in raw:
            visits = [u for row in trials for u in row["arms"][name]["suffix"]]
            d["suffix"][s][name] = {
                "n": len(visits),
                "hits": sum(t["intact"]["hit"] for t in visits),
                "held": sum(t["held"]["hit"] for t in visits),
            }
    d["search"] = []
    for t in read(root / "rules.json"):
        curves = t["rules"]
        rule = curves[t["selected"]]
        d["search"].append(
            {
                "count": len(curves),
                "chosen": rule["family"],
                "mse": rule["validation"],
                "variance": t["variance"],
                "nodes": rule["nodes"],
                "scalars": rule["scalars"],
                "mean": curves[0]["validation"],
                "linear": curves[1]["validation"],
                "tree": min(r["validation"] for r in curves if r["family"] == "tree"),
                "symbolic": min(r["validation"] for r in curves if r["family"] == "symbolic"),
            }
        )
    data = samples(root)
    d["machine"] = {
        s: machine([r for r in data if r.get("run") == s])
        for s in ("fit", "assess")
        if any(r.get("run") == s for r in data)
    }
    if "circuit" in d and (root / "movie.json").is_file():
        d["movie"] = film_record(root, d)
    return d


def brief(d):
    """A positive sign is not evidence that the effect size was reproduced."""
    name = d["choice"]
    s = "circuit" if "circuit" in d else "validation"
    a = d[s]["original"]
    b = d[s][name]
    original, replacement = (d["suffix"][s][k] for k in ("original", name))
    wires = d["configs"][name]["wire"]
    labels = ", ".join(map(str, wires[:-1])) + " and " + str(wires[-1])
    if s == "circuit":
        status = "passed" if d["passed"] else "failed"
        first = f"On fresh starts the frozen replacement {name} {status} the planned test."
    else:
        status = "passed" if not b["failed"] else "failed"
        first = f"The validation choice {name} {status} on the selection data. Independent assessment is pending."
    return (
        first + f" It uses rules for units {labels}. It stores {b['cost']['total']} numerical values "
        f"compared with {a['cost']['total']} in the original network. It reached the flag on "
        f"{b['hits']} of {b['starts']} starts, compared with {a['hits']} for the original. "
        f"The average difference in commands was {b['error']['mean']:.2%} of the full motor range. "
        f"Silencing unit 8 added an average of {b['delay']['mean']:.1f} decisions until arrival or "
        f"the time limit in the replacement and {a['delay']['mean']:.1f} in the original. "
        f"Under suppression, the replacement timed out on {replacement['n'] - replacement['held']} "
        f"of {replacement['n']} visits and the original on {original['n'] - original['held']} "
        f"of {original['n']}. The test required the same direction of change. "
        "The magnitude differed substantially."
    )


def explain_controls(r, d, assets):
    """Distinguish mean imitation, task completion and the size of the intervention."""
    from .hold_gallery import SITE

    rows = d["circuit"]
    action, shuffle, random = (rows[k] for k in ("direct", "shuffled", "random"))
    selected = rows[d["choice"]]
    r.text(
        f"The direct tree reproduces the reference commands with {action['error']['mean']:.2%} "
        f"mean error on the original trips but arrives in only {action['hits']} of "
        f"{action['starts']} resets when it drives. Shuffling the selected outputs gives "
        f"{shuffle['hits']} arrivals despite {shuffle['error']['mean']:.2%} error. "
        f"The random choice gives {random['hits']} arrivals and uses {random['cost']['total']} "
        f"scalars, compared with {selected['cost']['total']} in the frozen reconstruction. "
        "It matches the number of rules. The two sets of rules need different numbers of constants. "
        "One draw cannot characterize all random assignments."
    )
    r.text(
        f"The chosen controller averaged {abs(selected['steps_diff']['mean']):.1f} fewer decisions "
        f"to arrival but its return was {abs(selected['score_diff']['mean']):.3f} lower. "
        "The environment charges for squared motor commands. Faster arrival need not mean a higher return. "
        "These are descriptive comparisons after selection. The engineering pass allows the replacement "
        "to amplify the intervention and therefore cannot establish a matching mechanism."
    )
    if m := d.get("movie"):
        example = m["selected"]
        caption = (
            f"Reserved start {example['start']}, visit {example['visit'] + 1}, at decision "
            f"{m['still']} after the restart. The top row is the original controller. "
            "The bottom row is its replacement. The right column suppresses the aligned response. "
            "Only the edited replacement has yet to reach the flag."
        )
        r.md.append(f"[![{caption}]({assets}/{m['name']}.png)]({SITE}ars-replay.html)")
        r.md.append(caption)
        r.typ.append(f'#figure(image("../docs/{m["name"]}.png",width:94%),caption:[{caption}])')
        r.text(m["swing_note"])
        r.text(
            f"The example was chosen by the median difference in delay across {m['visits']} visits. "
            f"The delay was greater for the smaller controller on {m['positive']} visits, "
            f"equal on {m['tied']} and smaller on {m['negative']}. "
            "Both the first and the second visit contribute to a single paired start. "
            "The overall estimate averages these paired starts."
        )


def mechanism(d):
    """Print the actual selected coefficients. Reject a different formula layout."""
    c = d["configs"][d["choice"]]
    if c["wire"] != [4, 8, 11] or d["rules"][8]["terms"][1][:2] != ["abs", 1]:
        raise ValueError("Revisit the formula explanation for this selection")
    tree, velocity, affine = (d["rules"][i] for i in c["wire"])
    if tree["family"] != "tree" or affine["family"] != "affine":
        raise ValueError("Changed selected terms")
    t = tree["root"]
    a, b, u = velocity["coef"]
    hinge = velocity["terms"][1][2]
    h, j, k = affine["coef"]
    intercept, w4, w8, w11 = c["head"]
    return (
        f"Use the observed position x and signed velocity v. Rule 4 is a depth-{tree['depth']} tree. "
        f"It first asks whether x is at most {t[1]:.5f}. Its {tree['splits']} splits lead to "
        f"{tree['splits'] + 1} constant leaves. Rule 8 takes the positive part of "
        f"{a:.5f} {b:+.5f} v {u:+.5f} abs(v − {hinge:.5f}). Rule 11 takes the positive part "
        f"of {h:.5f} {j:+.5f} x {k:+.5f} v. Negative values become zero. With these outputs, "
        f"the raw command is {intercept:.5f} {w4:+.5f} rule4 {w8:+.5f} rule8 {w11:+.5f} rule11. "
        "The hyperbolic tangent limits the push to the motor range. Coefficients here are rounded. "
        "As the car moves faster to the left, the velocity rule gives a larger response. "
        "Through its negative weight this pushes the command to the left, all else equal."
    )


def decision(row):
    """Name the failed conditions without counting controls as attempted discoveries."""
    if not row["failed"]:
        return "clear"
    return ", ".join(row["failed"])


def interval(value, scale=1):
    a, b = value["interval"]
    return f"{scale * value['mean']:+.3f} ({scale * a:+.3f} to {scale * b:+.3f})"


def results_table(r, records, ids):
    """Show every failed constraint and pair of means at the same precision."""
    rows = []
    for k in ids:
        v = records[k]
        failed = (
            decision(v)
            if k not in ("original", "nominated", "top-two")
            else "reference"
            if k == "original"
            else "diagnostic"
        )
        rows.append(
            [
                k,
                str(v["cost"]["total"]),
                str(v["hits"]),
                f"{v['steps']['mean']:.1f}",
                f"{v['error']['mean']:.3%}",
                f"{v['projection']['mean']:+.3f}",
                f"{v['delay']['mean']:+.1f}",
                failed,
            ]
        )
    r.table(["Version", "Scalars", "Hits", "Steps", "Error", "Swap", "Delay", "Failed"], rows)


def detailed(r, d, s):
    """Display both the limits used for the decision and the two-sided descriptive intervals."""
    v = d[s]
    choice = d["choice"]
    a, b = v["original"], v[choice]
    n = d["audit"][s]
    r.section(
        "Validation estimates" if s == "validation" else "Fresh starts after the choice was frozen"
    )
    r.text(
        f"{n['arms']} controllers on {n['starts']} starts. The physical replay independently checked "
        f"{n['branches']:,} sequences containing {n['decisions']:,} motor commands. "
        f"The original and the selected version had {b['gains']} gains and {b['losses']} losses "
        f"in paired arrivals. The conservative lower bound was {100 * b['success_lower']:+.2f} percentage points. "
        f"The upper limit for command error was {b['error']['upper']:.3%}. These must be above "
        "−5 percentage points and below 5% of the motor range, respectively. All limits are one-sided at 95%."
    )
    r.text(
        f"The nearest eligible opposite directions were available in {b['matches']} starts. "
        "A swap copies the other response once. Its projection measures the change toward the original donor "
        "command. A hold sets the same response to zero from that decision to the end of the trip. "
        "Delay counts the added decisions until arrival or the original time limit. "
        "Both effects need positive lower limits in both versions."
    )
    r.table(
        ["Version", "Swap lower", "Delay lower", "Visits", "Arrived", "Held arrival"],
        [
            [
                k,
                f"{v[k]['projection']['lower']:.4f}",
                f"{v[k]['delay']['lower']:.2f}",
                str(t["n"]),
                str(t["hits"]),
                str(t["held"]),
            ]
            for k in ["original", choice]
            for t in [d["suffix"][s][k]]
        ],
    )
    r.text(
        "Arrived and Held arrival count suffixes, including both visits from a matched trip. "
        "Visits from a trip remain together in every resample. Paired mean changes below are "
        "replacement minus original, with two-sided 95% percentile intervals over starts."
    )
    r.table(
        ["Quantity", "Paired change"],
        [
            [label, interval(b[k + "_diff"])]
            for k, label in (
                ("steps", "Steps"),
                ("score", "Return"),
                ("projection", "Swap"),
                ("delay", "Delay"),
            )
        ],
    )
    p = d["paths"][s]
    r.text(
        f"Changing the incoming velocity or position term of unit 8 leaves all other neurons intact. "
        f"The largest arithmetic discrepancy was {p['residual']:.3g}. The mean sum of absolute changes "
        f"in all outgoing terms was {p['total']['mean']:.4f}, compared with an absolute net change of "
        f"{p['net']['mean']:.4f}. Opposing terms can cancel. Across pairs of neurons the largest absolute "
        f"departure from additivity was {p['raw_pair']['maximum']:.3g} before and "
        f"{p['pair']['maximum']:.4f} after the motor bound. The latter can arise from saturation alone."
    )
    r.table(
        ["Changed term", "Projection", "Matched mean", "Excess"],
        [
            [
                label,
                f"{p[k]['units'][8]['mean']:+.6f}",
                f"{p[k]['matched']['mean']:+.6f}",
                interval(p[k]["excess"]),
            ]
            for k, label in (
                ("position", "Position"),
                ("velocity", "Velocity"),
                ("single", "Whole unit"),
            )
        ],
    )
    r.text(
        "Controls use four fixed peers close in absolute weight on the corresponding edge. "
        "The pairs have similar positions by design and opposite velocities. This limits what the "
        "position comparison can tell us about the rest of the state space."
    )
    r.text(
        "Hits count full trips. Steps include the horizon for misses. Error averages absolute "
        "differences on the same original observations, divided by the full action range. Swap and "
        "Delay give means, while Failed uses bounds, with clear meaning every condition was met."
    )
    if s == "validation":
        for key in ("partial", "fit"):
            results_table(r, v, [k for k in v if k.startswith(key + "-")])
        r.text(
            "The extra diagnostic edits were ineligible for selection. Nominated substitutes unit 8 "
            "alone. Top-two substitutes the two highest-ranked responses together."
        )
        results_table(r, v, ["original", "nominated", "top-two"])
        return
    results_table(r, v, list(v))
    r.text(
        "Only the frozen choice tests the hypothesis. Random refits a new head on a fixed random set "
        "of the same width. Shuffled permutes the chosen outputs before the head. Means replaces the "
        "aligned rules by discovery means. Constant uses the average command. Direct uses an action "
        "tree with the same ceiling on stored numbers. Missing aligned paths have zero effect by design."
    )
    r.text(
        "Small initial velocity changes are separate from acceptance. Each row gives the chosen "
        "controller and original on the same positions, then differences in steps and return."
    )
    r.table(
        ["Initial velocity", "Original hit", "Chosen hit", "Steps", "Return"],
        [
            [
                sign,
                f"{a['sensitivity'][key]['hit']['mean']:.1%}",
                f"{b['sensitivity'][key]['hit']['mean']:.1%}",
                interval(b["sensitivity"][key]["steps_diff"]),
                interval(b["sensitivity"][key]["score_diff"]),
            ]
            for key, sign in (("minus", "−0.002"), ("plus", "+0.002"))
        ],
    )


def lesson(d):
    """The selected architecture, all control widths and anomalous suffixes remain visible."""
    v = d["validation"]
    chosen = d["choice"]
    costs = v[chosen]["cost"]
    return (
        f"The two-rule version reached the flag on {v['fit-02']['hits']} of "
        f"{v['fit-02']['starts']} validation starts. Its command error was "
        f"{v['fit-02']['error']['mean']:.2%}, and it had no aligned unit 8. "
        f"The selected reconstruction has {costs['paths']} wired responses, "
        f"{costs['splits']} tree splits and {costs['terms']} weighted expression terms. "
        f"It has {costs['original']} original coefficients and {costs['fitted']} fitted scalars. "
        f"The original normalization needs {v['original']['cost']['normalization']} extra values, "
        "excluded from the size criterion. Compactness here counts numbers. It does not measure "
        "execution time or cognitive difficulty. Preserving the signs of two particular changes "
        "does not establish that the internal calculations are interchangeable."
    )


def describe(r, d, assets="../docs"):
    """Generate the same numerical account for the study, paper and experiment notebook."""
    heading = "Replacing the shallow MountainCar controller"
    r.md.append("## " + heading)
    r.typ.append("#pagebreak()\n= " + heading)
    r.text(brief(d))
    r.text(mechanism(d))
    r.text(lesson(d))
    r.md.append(f"![{CAPTION}]({assets}/ars-circuit.svg)")
    r.typ.append(f'#figure(image("../docs/ars-circuit.svg",width:100%),caption:[{CAPTION}])')
    r.md.append(CAPTION)
    if "circuit" in d:
        detailed(r, d, "circuit")
        explain_controls(r, d, assets)
    detailed(r, d, "validation")
    r.section("Predicting hidden responses before closing the feedback loop")
    r.text(
        "Each row compares mean squared errors on the validation sample. Tree and Formula show the "
        "best error within that family. The shortest rule within the registered tolerance supplies "
        "the selected error. This rule can have a larger error than the best predictor. The exact "
        "original computation reproduced all response values, including the two motor targets. "
        "The bounded and raw motor rules are diagnostics. They do not enter the replacement readout."
    )
    rows = []
    for i, t in enumerate(d["search"]):
        label = f"U{i}" if i < len(d["rules"]) else ("Raw" if i == len(d["rules"]) else "Motor")
        rows.append(
            [
                label,
                t["chosen"],
                *[f"{t[k]:.3g}" for k in ("mean", "linear", "tree", "symbolic", "mse")],
                str(t["scalars"]),
            ]
        )
    r.table(["Target", "Selected", "Mean", "Linear", "Tree", "Formula", "Error", "Scalars"], rows)


def film_record(root, d):
    """Tie each caption to its source trajectory, including the observation at the chosen still."""
    from .circuit_movie import choose, paths, visits
    from .circuit_replay import describe_turns, summary

    m = read(root / "movie.json")
    folder = root.parent.parent / "docs"
    if any(content(folder / f) != sha for f, sha in m["sha256"].items()):
        raise ValueError("Circuit film no longer matches the release")
    key = d["choice"]
    rows = read(root / "circuit/trials.json")
    items = visits(rows, key)
    chosen = choose(items)
    tracks = paths(root, key, rows[chosen["start"]], chosen)
    totals = summary(items)
    if not (
        chosen == m["selected"]
        and all(totals[k] == m[k] for k in ("visits", "median", "positive", "negative", "tied"))
        and [len(a["commands"]) for a in tracks] == m["steps"]
        and all(m["hits"])
        and [float(a["commands"][0]) for a in tracks] == m["commands"]
        and [a["hit"] for a in tracks] == m["hits"]
        and m["still"] == m["steps"][1]
        and m["steps"][3] > m["still"] >= max(m["steps"][:3])
    ):
        raise ValueError("Explanation and film disagree")
    m["velocity_at_still"] = float(tracks[3]["states"][m["still"], 1])
    m["swing_note"] = describe_turns(m, tracks)
    m["push_at_still"] = float(tracks[3]["commands"][m["still"]])
    if not (m["velocity_at_still"] < 0 < m["push_at_still"] and m["initial"][1] > 0):
        raise ValueError("The direction of motion requires a new explanation")
    return m


def preview(d):
    """Explain controls, the common first action, subsequent feedback and visit-level exceptions."""
    from .hold_gallery import SITE

    m = d["movie"]
    row = m["selected"]
    left, right, small, held = m["steps"]
    a, b, u, v = m["commands"]
    chosen = d["choice"]
    n = d["circuit"]["original"]
    c = d["circuit"][chosen]
    visits = d["suffix"]["circuit"][chosen]
    name = m["name"]
    movie = f"{SITE}{name}.mp4"
    url = f"{SITE}ars-replay.html?start={row['start']}&visit={row['visit'] + 1}"
    return (
        "### MountainCar · Same direction, different delay\n\n"
        "The original network and a smaller model made from three rules both push the car "
        "back and forth to build momentum. **Read across each row.** The left car uses its usual commands. "
        "On the right we set the response of neuron 8 in the top row, or its fitted velocity rule in the bottom row, "
        "to zero for the rest of the trip. The purple car here is the "
        "unchanged three-rule model.\n\n"
        f"**Watch the push bar and the slope.** All four cars start just left of the valley floor, "
        f"rolling downhill to the right at {m['initial'][1]:+.4f}. They pass the bottom on decision {m['crossed']}. "
        f"At the first decision the edit changes the original push from "
        f"{a:+.3f} to {b:+.3f} and the smaller model’s push from {u:+.3f} to {v:+.3f}. "
        "A stronger push to the right on this pass does not guarantee an earlier finish.\n\n"
        f"[![Four cars on the same hill. At decision {right}, only the car with the velocity rule silenced "
        f"is still moving.](docs/{name}.gif)]({movie})\n\n"
        f"**Follow the two bottom cars.** Position increases to the right. {m['swing_note']} "
        "Use **Jump to a turnaround** in the replay to compare them.\n\n"
        f"**Pause at {m['still'] / (m['fps'] / 2):.2f} seconds** (decision {m['still']}). "
        f"The original cars reached the flag in {left} and {right} decisions. The lower-left car took {small}. "
        f"The lower-right car is rolling left at {m['velocity_at_still']:+.4f} even as its next push points right "
        f"({m['push_at_still']:+.3f}). It has to swing back again. It reaches the flag at decision {held}. "
        f"The extra delay is {row['original']} decisions in the network and {row['new']} in the smaller model. "
        "The numbers at the bottom compare the two cars in each row. A car that arrives freezes.\n\n"
        f"Across {n['matches']} matched starts, the average delay, capped at the original time limit, "
        f"was **{n['delay']['mean']:.1f} versus "
        f"{c['delay']['mean']:.1f} decisions**. The preselected test required the direction to match. "
        f"The difference in size was {interval(c['delay_diff'])} decisions, with a paired 95% interval. "
        f"This film shows the visit nearest the median difference. The smaller model’s delay was larger on "
        f"{m['positive']} visits, smaller on {m['negative']} and equal on {m['tied']}. "
        f"It ran out of time on {visits['n'] - visits['held']} silenced visits. In the viewer, **Time limit** "
        "shows one of those misses.\n\n"
        f"[Full MP4]({movie}) · [Replay this visit and counterexamples]({url}) · "
        "[Exact rules and controls](reports/experiments/ars-circuit/experiment.md) · "
        "[How we chose the visit](docs/ars-circuit.md#how-the-illustration-will-be-chosen)"
    )
