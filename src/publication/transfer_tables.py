"""Display per-policy evidence using one table source for the paper and reports."""

from . import motion_readout
from .transfer import TRIALS


def interval(estimate):
    value = estimate["mean"]
    if estimate["ci"] is None:
        return f"{value:+.5g} (insufficient pairs for an interval)"
    lo, hi = estimate["ci"]
    return f"{value:+.5g} ({lo:+.5g} to {hi:+.5g})"


def point_row(label, metrics):
    """The median excludes non-arrivals. Every trip contributes to the other columns."""
    first = metrics["first_median"]
    return [
        label,
        f"{metrics['arrived']}/{metrics['starts']}",
        f"{first:.1f}" if first is not None else "—",
        f"{metrics['in_target']['mean']:.1%}",
        f"{metrics['closest']['mean']:.5f}",
        f"{metrics['crossed']['mean']:.1%}",
    ]


def _trials(r, row):
    key = row["key"]
    forward = key in ("swimmer", "hopper")
    rows = []
    point = []
    for phase in TRIALS:
        if phase not in row["trials"]:
            continue
        record = row["trials"][phase]
        for arm, a in record["metrics"].items():
            if phase == "controls" and arm == "actor":
                continue
            if key == "pointmass":
                point.append(point_row(phase if arm == "actor" else arm, a))
            summary = f"{a['speed']['mean']:.4f}" if forward else f"{a['arrived']}/{a['starts']}"
            rows.append(
                [
                    phase if arm == "actor" else arm,
                    str(a["starts"]),
                    summary,
                    f"{a['steps']['mean']:.1f}",
                    f"{a['return']['mean']:.2f}",
                    str(a["fell"]),
                    str(a["cap"]),
                ]
            )
    if not rows:
        return
    r.table(
        [
            "Phase or arm",
            "Starts",
            "Speed" if forward else "Arrivals",
            "Steps",
            "Return",
            "Falls",
            "Cap",
        ],
        rows,
    )
    if point:
        r.table(["Phase or arm", "Arrivals", "First entry", "Occupancy", "Closest", "Crossed"], point)
        r.text(
            "First entry is the median decision among trips that reached the target, including "
            "entries at reset. Occupancy averages each trip's fraction of post-command states "
            "inside the target. Closest averages minimum distance to the center, including reset. "
            "Crossed is the fraction entering the opposite half-plane relative to the starting radius. "
            "A lateral detour can cross that plane without ever entering the target."
        )
    if "controls" in row["trials"]:
        a = row["trials"]["controls"]["contrast"]
        r.text(
            "Zero and uniform random actions use the intact pilot's reset seeds. "
            + ("Contrasts use forward speed." if forward else "Contrasts use arrival fractions.")
            + " The original minus control estimates with paired 95% intervals are "
            + " and ".join(
                f"{interval({'mean': a[k]['delta'], 'ci': a[k]['ci']})} for {k}"
                for k in ("zero", "random")
            )
            + "."
        )
        if not forward:
            from .transfer_motion import rate_note

            r.text(rate_note(row["trials"]["controls"]["metrics"]))
    if row["failed"]:
        r.text(
            "Qualification failed in "
            + row["failed"]
            + ". Interpret this result as an implementation or behavior check only."
        )
    checks = [v["audit"] for v in row["trials"].values() if v.get("audit")]
    if checks:
        count = sum(c["decisions"] for c in checks)
        stages = ", ".join(c["stage"] for c in checks)
        note = (
            f"The offline trajectory audit covered {count:,} commands across the following phases "
            f"({stages}). It checked arrivals, stops, speed, return totals and the sampling indices from the archives."
        )
        if key.startswith("car-"):
            note += " An independent calculation also reproduced each recorded position, velocity, target crossing and effort cost."
        elif key == "pointmass":
            note += (
                " The recorded physical states also reproduce the observations, proximity, control "
                "penalty and reward at each step. Arrival includes reset. Occupancy counts only "
                "states after commands, so a brief crossing need not imply staying inside."
            )
        r.text(note)
        if pilot := row["trials"]["pilot"].get("audit"):
            r.text(
                f"In the intact pilot, {pilot['exact_limit_fraction']:.2%} of motor values were exactly at a command limit. "
                "The maximum discrepancy from computing the output constraint in double precision "
                f"was {pilot['bounded_max_error']:.3g}."
            )


def _math(r, row, detail):
    if not row["inventory"]:
        return
    r.text(
        f"Discovery yielded {sum(row['varying'])} varying and "
        f"{row['n'] - sum(row['varying'])} constant responses. All retain individual records."
    )
    if "primary" not in detail:
        return
    s = detail["primary"]
    r.text(
        f"The primary transfer comparison uses {s['rotations']} rotations and "
        f"{s['starts']} new starts. The other rules use {detail['secondary']['linear']['rotations']} rotations. "
        "Positive gaps favor the native responses. Intervals use crossed resampling of starts and rotation banks."
    )
    labels = {
        "depth3": "Depth 3",
        "depth2": "Depth 2",
        "depth4": "Depth 4",
        "symbolic": "Formula",
        "linear": "Linear",
        "mean": "Mean",
    }
    r.table(
        ["Predictor", "Native", "Rotated", "Gap", "Low 95%", "High 95%"],
        [
            [labels[k], *[f"{v:.5f}" for v in (a["native"], a["rotated"], a["delta"], *a["ci"])]]
            for k, a in {"depth3": s, **detail["secondary"]}.items()
        ],
    )


def _language(r, row, detail):
    q = row["writer"]
    if not q["count"]:
        return
    r.text(
        f"Qwen provided {q['valid']} descriptions with all required fields in {q['count']} "
        f"requests, including the control panel. {q['over_budget']} exceeded the word limit. "
        "No entry is filtered on length."
    )
    if c := row.get("calibration"):
        acc = c["accuracy"]
        verdict = "passed" if c["passed"] else "failed"
        r.text(
            f"Gemma {verdict} calibration. Accuracy was {acc['exact']:.1%} for a known rule, "
            f"{acc['wrong']:.1%} for its reversal and {acc['absent']:.1%} without a description."
        )
    if "language" not in detail:
        return
    lang = detail["language"]
    r.table(
        ["Basis", "Assigned", "Shuffled", "Gain", "Low 95%", "High 95%", "Untied"],
        [
            [
                k.capitalize(),
                *[f"{v:.2%}" for v in (a["accuracy"], a["shuffled_accuracy"], a["gain"], *a["ci95"])],
                f"{a['untied_accuracy']:.2%}" if a["untied_accuracy"] is not None else "—",
            ]
            for k in ("native", "rotated")
            for a in [lang[k]]
        ],
    )
    r.text(
        f"The native description advantage is {lang['native']['conclusion']}. "
        f"Gemma produced {lang['native']['profile']['answer_patterns']} distinct sequences "
        f"over {row['n']} native targets. Untied accuracy excludes exact activation ties."
    )
    if note := detail.get("precision_note"):
        r.text(note)
        distinct = detail["distinct_pairs"]
        native = distinct["native"]
        r.text(
            f"A post hoc check kept the {distinct['pairs']} numerically distinct pairs and the "
            f"original reassignments. Native accuracy was {native['accuracy']:.3%} versus "
            f"{native['shuffled_accuracy']:.3%} after reassignment. The reader still failed its "
            "separate known-answer check. This subset cannot establish explanation quality."
        )


def _interventions(r, row, detail):
    if row["matches"] is None:
        return
    r.text(
        f"Matching covered {row['matches']} of {row['budget']} scheduled test starts. "
        "The estimates below condition on a match. Both directions count equally within each start."
    )
    if detail.get("identical") is not None:
        r.text(
            f"Commands were identical on {detail['identical']:.1%} of matches. "
            "Those projections count as zero. Each registered comparison uses the same recipients."
        )
    if not detail.get("candidates") or not row["matches"]:
        r.text("No discovery candidate with a held-out match was available.")
        return
    for c in detail["candidates"]:
        if "effects" not in c:
            continue
        data = c["effects"]
        r.text(
            f"Layer {c['layer']}, unit {c['unit']} was selected in discovery. "
            f"Mean projected command change was {interval(data['swap_projection'])}. "
            f"Its advantage over same-layer peers was {interval(data['over_peers'])}, "
            f"and over equal-length random directions {interval(data['over_random'])}. "
            f"The rule's sign accuracy gain over shuffling was {interval(data['sign_gain'])}. "
            "Intervals are pointwise paired 95% intervals."
        )
        forward = row["key"] in ("swimmer", "hopper")
        arms = c["outcomes"]
        r.table(
            ["Arm", "Projection", "Motor MAE", "Steps", "Speed" if forward else "Hit", "Fell"],
            [
                [
                    k.replace("_", " "),
                    *[
                        f"{a[name]['mean']:.4f}"
                        for name in (
                            "projection",
                            "action_mae",
                            "steps",
                            "speed" if forward else "hit",
                            "fell",
                        )
                    ],
                ]
                for k, a in arms.items()
            ],
        )
        r.text(
            "Motor MAE is the mean absolute change per bounded command component. "
            "Later outcomes refer to the suffix after the matched state. "
            "A held replacement continues until the task ends. Other changes last one decision."
        )
        r.text(
            "The next table shows the change from the original motion after five decisions or at an earlier stop. "
            "Mean x speed uses the elapsed part of that window. Other rows describe the last pose. "
            "Each column gives a signed paired mean and a pointwise 95% interval. "
            "Opposite changes can cancel across the two directions of a swap. "
            + motion_readout.NOTES[row["key"].split("-")[0]]
        )
        r.table(
            ["Early change", "Donor swap", "Random direction"],
            motion_readout.rows(row["key"], data, interval),
        )
        if forward:
            r.text(
                "For the full remaining trip, paired changes in mean x speed from the original were "
                + ", ".join(
                    f"{k.replace('_', ' ')} {interval(arms[k]['speed']['minus_original'])}"
                    for k in ("swap", "held_zero", "held_mean")
                )
                + "."
            )
        if row["key"] == "pointmass":
            r.table(
                ["Arm", "Occupancy", "Closest", "Crossed"],
                [
                    [
                        k.replace("_", " "),
                        f"{a['in_target']['mean']:.2%}",
                        f"{a['closest']['mean']:.6f}",
                        f"{a['crossed']['mean']:.2%}",
                    ]
                    for k, a in arms.items()
                ],
            )
            r.text(
                "The simulator runs to a fixed horizon. The remaining step count is therefore "
                "fixed by the chosen visit. Here occupancy, closest distance and crossing use only "
                "post-edit states. Crossing uses the radius at the visit. Paired occupancy changes "
                "relative to the original, in fractions of the remaining trip, were "
                + ", ".join(
                    f"{k.replace('_', ' ')} {interval(arms[k]['in_target']['minus_original'])}"
                    for k in ("swap", "held_zero", "held_mean")
                )
                + "."
            )
        r.text(
            "Changes in remaining decisions relative to the original, with paired 95% intervals, were "
            + ", ".join(
                f"{k.replace('_', ' ')} {interval(arms[k]['steps']['minus_original'])}"
                for k in ("swap", "held_zero", "held_mean")
            )
            + (
                ". A short trip can also reflect an early fall."
                if row["key"] in ("hopper", "walker")
                else "."
            )
            + " The fraction with any activation "
            "outside that layer’s discovery ranges was "
            f"{data['swap_outside']['mean']:.2%} for a swap and {data['random_outside']['mean']:.2%} "
            "for a matched random perturbation."
        )


def describe(r, row, detail):
    """Report qualifications before any estimates for each controller."""
    r.section(row["name"])
    shape = " → ".join(map(str, row["architecture"]))
    r.text(
        f"The released {row['algorithm']} controller has widths {shape} from input to motor. "
        f"The archive records {row['trained_steps']:,} training steps and seed {row['seed']}. "
        "The policy remains fixed."
    )
    if "pilot" in row["trials"]:
        ref = row["trials"]["pilot"]["metrics"]["actor"]["reference"]
        r.text(
            f"The Stable Baselines3 {row['sb3']} reference comparison covered {ref['decisions']:,} "
            f"decisions, {ref['hidden_values']:,} hidden values and {ref['motors']:,} motor values. "
            f"Maximum absolute discrepancies were {ref['max_hidden_error']:.3g} for hidden values "
            f"and {ref['max_action_error']:.3g} for bounded commands. "
            "This checks the adapter on the archived inputs. It does not reproduce the original hardware."
        )
    _trials(r, row)
    _math(r, row, detail)
    _language(r, row, detail)
    _interventions(r, row, detail)
    if "velocity" in detail:
        from .velocity_claims import describe as show_directions

        show_directions(r, detail["velocity"])
