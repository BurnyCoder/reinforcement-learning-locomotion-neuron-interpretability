"""Display the sustained perturbations separately from the frozen short goal-swap study.

Only recorded physical positions enter the movies. The fixed screen targets,
replication contrasts and illustrative start rule come from ant-clamp-protocol.md.
"""

from collections import defaultdict

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read

ORDER = ("pilot", "screen", "replicate", "bearings")
CAPTIONS = {
    "pilot": "Pilot",
    "screen": "Discovery",
    "replicate": "Replication",
    "bearings": "Full circle",
}


def heading(c):
    """Use physical directions in the initial goal frame and the world vertical axis."""
    if c["name"] == "sideways":
        return "Leftward shift" if c["sign"] > 0 else "Rightward shift"
    if c["name"] == "rotation":
        return "Counterclockwise turn" if c["sign"] > 0 else "Clockwise turn"
    return "Reduced progress"


def unit(c):
    return f"L{c['layer']} U{c['unit']}"


def source(f, j):
    """Join the warmup and three branches without duplicating the common starting frame."""
    arms = ("original", f"random{j}", f"full{j}")
    warm = f["warm"]
    data = {"state": [], "arrived": [], "axis": f["axis"], "goal": f["goal"]}
    for name in arms:
        q = f[name + "_state"]
        if not (
            np.array_equal(q[0], warm[-1])
            and len(q) == 1 + len(f[name + "_actions"])
            and np.isfinite(q).all()
        ):
            raise ValueError("Mismatched or invalid replay")
        data["state"].append(np.vstack([warm[:-1], q]))
        data["arrived"].append(bool(f[name + "_hit"]))
    return data


def read_study(folder):
    """Check all phase hashes before publishing pilot or paired results."""
    from .ledger import machine, samples

    if not folder.is_dir():
        return {}
    out = {}
    lock = folder / "freeze.json"
    if lock.is_file():
        out["lock"] = fingerprint(lock)
    for name in ORDER:
        f = folder / name / "summary.json"
        if not f.is_file():
            continue
        r = read(f)
        if not (r["phase"] == name and r["complete"]):
            raise ValueError("Unverified Ant phase")
        for file, digest in r.pop("hashes").items():
            if fingerprint(f.parent / file) != digest:
                raise ValueError("Unverified Ant trajectory")
        if name in ("replicate", "bearings"):
            if not out.get("lock") or out["lock"] != r["lock"]:
                raise ValueError("Unfrozen Ant comparison")
            if [x["candidate"] for x in r["outcomes"]] != out["screen"]["candidates"]:
                raise ValueError("Changed Ant candidates after screening")
        out[name] = r
    if not out:
        return {}
    by_phase = defaultdict(list)
    for row in samples(folder):
        by_phase[row["run"]].append(row)
    out["machine"] = {k: machine(v) for k, v in by_phase.items()}
    if (folder / "movies.json").is_file():
        from .film_arrivals import first_hits
        from .film_release import attach as attach_release
        from .film_signals import attach
        from .hold_gallery import distribution, validate

        out["movies"] = validate(folder, out)
        out["effects"] = distribution(folder, out)
        out["timing"] = first_hits(folder, out["replicate"], out["movies"])
        attach(out)
        attach_release(folder, out)
    return out


def progress(data):
    """Machine percentages include concurrent work. Process data measure the simulation itself."""
    completed = [CAPTIONS[name] for name in ORDER if name in data]
    yield "### Sustained Ant follow-up"
    yield (
        "Completed stages include " + ", ".join(completed) + ". This is an additional study. "
        "See the [protocol](ant-clamp-protocol.md) and [results](experiments/ant-hold/experiment.md)."
    )
    lines = [
        "| Phase | Samples | CPU | RAM | GPU | VRAM | Worker CPU | Worker RAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, m in data.get("machine", {}).items():
        values = [m[k] for k in ("cpu", "ram", "gpu", "vram")] + [
            m["worker"][k] for k in ("cpu", "ram")
        ]
        lines.append(
            f"| {phase} | {m['samples']} | "
            + " | ".join("—" if x is None else f"{x:.2f}%" for x in values)
            + " |"
        )
    yield "\n".join(lines)
    yield (
        "The first four percentages cover the entire machine. The last two isolate the "
        "simulation and descendants. Simulation uses CPU. Unrelated programs contribute "
        "to whole-machine GPU and memory. Short phases may lack a stable CPU sample."
    )


def span(a):
    return f"{a['mean']:+.3f} ({a['ci'][0]:+.3f} to {a['ci'][1]:+.3f})"


def summary(r, data):
    """Use the same tables in the full paper, online report and experiment notebook."""
    from sustained.design import FREE, HOLD, WARM

    from .evidence_notes import example_note

    r.md.append("## Sustained single-neuron interventions in Ant")
    r.typ.append("#pagebreak()\n= Sustained single-neuron interventions in Ant")
    example_note(r, data)
    r.text(
        f"The goal remains fixed. After {WARM} ordinary decisions, one hidden output is held "
        f"for {HOLD} decisions, then released for up to {FREE} more. A success ends the trial. "
        "These additional experiments follow the negative five-step target-swap test. They "
        "ask whether changing one response for longer produces a visible, repeatable movement."
    )
    if p := data.get("pilot"):
        r.text(
            f"Identity reinsertion reproduced the original poses, commands and health records in "
            f"all {p['sham_layers']} layers on {p['n']} pilot starts."
        )
    if not (s := data.get("screen")):
        return
    r.section("Discovery screen")
    r.text(
        f"Across {s['n']} new bodies, {s['contrasts']:,} unit, level and start combinations tested "
        "zero, an upper percentile and the largest sampled activation. Repeated values reuse the "
        f"same deterministic trajectory. The stability criterion held in {s['stable_fraction']:.1%} "
        "of these combinations. Selection favored a large mean with low variation across starts."
    )
    r.table(
        ["Outcome", "Unit", "Level", "Value", "Mean", "SD"],
        [
            [
                heading(c),
                unit(c),
                c["level"],
                f"{c['value']:.4f}",
                f"{c['screen_mean']:+.3f}",
                f"{c['screen_sd']:.3f}",
            ]
            for c in s["candidates"]
        ],
    )
    r.text(
        "Discovery means are signed raw changes. Leftward travel and counterclockwise rotation "
        "are positive. Lost progress is positive for slowing along the initial goal axis. "
        "Movement is in simulator units and torso rotation is in degrees. Rotation and direction "
        "of travel can differ. These estimates were used to select the neurons."
    )
    if not (test := data.get("replicate")):
        return
    r.section("Fresh starts and matched interventions")
    r.text(
        f"Replication used {test['n']} new starts with targets within 15 degrees of the positive "
        "horizontal axis. The first table uses signs fixed by discovery. Each directional change "
        "must exceed the practical minimum. Each control advantage must exceed zero. Lower bounds "
        "use the 0.05/9 quantile of 10,000 paired reset resamples. At least 90% of held trials must "
        "remain upright and healthy. Ordinary 95% intervals are pointwise."
    )
    table = []
    for row in test["outcomes"]:
        c = row["candidate"]
        a = row["arms"]["full"]
        con = row["contrasts"]
        table.append(
            [
                unit(c),
                f"{row['margin']:.1f}",
                *[f"{con[k]['lower']:+.3f}" for k in ("original", "peer", "random")],
                f"{a['stable']:.1%}",
                "Pass" if row["passed"] else "Fail",
            ]
        )
    r.table(["Neuron", "Minimum", "Effect low", "Peer low", "Random low", "Stable", "Verdict"], table)
    for j, row in enumerate(test["outcomes"]):
        c = row["candidate"]
        arms = row["arms"]
        ctrl = row["contrasts"]
        if data.get("movies"):
            r.typ.append("#pagebreak()")
        r.section(unit(c) + " · " + heading(c))
        r.text(
            f"Signed effect {span(ctrl['original'])}. Advantage over matched peers {span(ctrl['peer'])} "
            f"and random directions {span(ctrl['random'])}. The median change was "
            f"{ctrl['original']['median']:+.3f}. The predicted sign appeared on "
            f"{ctrl['original']['positive']:.1%} of starts. We show start "
            f"{row['illustration']}, one of the starts closest to the median signed change. Each row below shows "
            "the three raw changes from the intact controller at release. Arrival is measured "
            "through the end of the limited recovery window."
        )
        r.table(
            ["Intervention", "Left", "Turn (°)", "Lost", "Stable", "Arrival", "Outside"],
            [
                [
                    k.capitalize(),
                    *[f"{v:+.3f}" for v in x["matrix"]],
                    f"{x['stable']:.1%}",
                    f"{x['arrival']:.1%}",
                    "—" if k == "original" else f"{x['outside']:.1%}",
                ]
                for k, x in arms.items()
            ],
        )
        if data.get("movies"):
            from .hold_gallery import illustrated

            illustrated(r, data["movies"][j], row)
    r.text(
        "Outside is the mean fraction of edited steps where at least one layer coordinate "
        "lies beyond its discovery range. A half-strength hold moves the current response halfway "
        "to the selected value on each step. A pulse lasts one decision. Random directions use "
        "the signed perturbation magnitude recorded in the corresponding full treatment."
    )
    r.text(
        "Simultaneous changes across several motion measures imply that an edit can have more "
        "than one consequence. Holding even a naturally observed value across strides can "
        "put the network into a state it rarely visits on its own."
    )
    if gen := data.get("bearings"):
        if data.get("effects"):
            r.typ.append("#pagebreak()")
        r.section("Do the directions persist around the full circle?")
        r.text(
            f"The exploratory check includes {gen['n']} fresh starts with uniformly distributed "
            "target bearings. Positive effects refer to the direction selected in the original screen."
        )
        r.table(
            ["Unit", "Effect", "Low 95%", "High 95%", "Stable", "Arrival"],
            [
                [
                    unit(row["candidate"]),
                    *[f"{v:+.3f}" for v in (a["effect"]["mean"], *a["effect"]["ci"])],
                    f"{a['stable']:.1%}",
                    f"{a['arrival']:.1%}",
                ]
                for row in gen["outcomes"]
                for a in [row["arms"]["full"]]
            ],
        )
        r.text(
            "The intervals for rightward travel and counterclockwise rotation included zero. "
            "Reduced forward progress persisted on average, with a lower share of upright and "
            "healthy trials than in the original sector. This exploratory comparison has no "
            "peer or random-direction arms. The estimates are averages over directions and "
            "do not guarantee the same sign at every bearing."
        )
        if data.get("effects"):
            from .hold_gallery import SITE

            note = (
                "Each point shows the change relative to the original for a single start. "
                "Positive values follow the predicted direction. Vertical scales are shared "
                "within each row. Gold markers identify the filmed starts. Extreme yaw values "
                "include full turns and rotations near a vertical torso axis."
            )
            r.md.append(f"![{note}]({SITE}ant-bearings.svg)")
            r.typ.append(f'#figure(image("../docs/ant-bearings.svg",width:100%), caption: [{note}])')
            r.text(
                "Post hoc yaw check. The largest absolute difference in each sample came "
                "from an inverted unedited body. A rotation in projection can then be hard "
                "to interpret. We keep all starts in the main calculation."
            )
            for label, study in [("Narrow sector", test), ("Full circle", gen)]:
                check = study["outcomes"][1]["diagnostic"]
                r.text(
                    f"{label}. Excluding start {check['extreme']} "
                    f"({check['extreme_effect']:+.1f} degrees) gives a mean of "
                    f"{check['omit_one']:+.1f} degrees. Restricting to the {check['stable_n']} "
                    f"starts with a stable original gives {check['stable_mean']:+.1f} degrees."
                )
