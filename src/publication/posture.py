"""Verified public inventory of posture changes, using the same evidence for all outputs."""

from collections import defaultdict

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from posture.selection import NAMES, SPLITS

from .holds import unit


def label(c):
    """Report anatomical component and frozen sign even if replication disagrees."""
    key, f, s = c["name"], c["feature"], c["sign"]
    direction = "up" if s == 1 else "down"
    if key == "foot":
        return f"Foot {f} lift"
    if key == "hip":
        return f"Hip {f - 8} {'positive' if s == 1 else 'negative'}"
    if key == "lean":
        return f"{'X' if f == 6 else 'Y'} axis {direction}"
    return {
        "left": "Leftward shift",
        "crouch": "Lower torso",
        "spring": "Peak clearance",
        "inversion": "Time inverted",
    }[key]


def read_posture(root):
    """Require the original order, freeze and exact evidence before publishing results."""
    from .ledger import machine, samples

    result = {}
    for phase in SPLITS:
        path = root / phase / "summary.json"
        if not path.exists():
            continue
        row = read(path)
        if not row["complete"] or phase != row["phase"]:
            raise ValueError(f"Incomplete posture {phase}")
        hashes = row.pop("hashes")
        if not hashes or any(fingerprint(path.parent / p) != h for p, h in hashes.items()):
            raise ValueError(f"Changed posture {phase} data")
        if phase in ("replicate", "bearings"):
            choices = [r["candidate"] for r in row["outcomes"]]
            if choices != result["screen"]["chosen"] or row["lock"] != fingerprint(
                root / "freeze.json"
            ):
                raise ValueError("Invalid replication or bearing study")
            if [r["name"] for r in choices] != list(NAMES):
                raise ValueError("Reordered Ant contrasts")
        result[phase] = row
    if not result:
        return {}
    if (root / "freeze.json").exists():
        frozen = read(root / "freeze.json")
        if frozen["chosen"] != result["screen"]["chosen"] or frozen["screen"] != fingerprint(
            root / "screen/summary.json"
        ):
            raise ValueError("Altered frozen choices")
        result["lock"] = fingerprint(root / "freeze.json")
    groups = defaultdict(list)
    for row in samples(root):
        groups[row["run"]].append(row)
    result["machine"] = {phase: machine(rows) for phase, rows in groups.items()}
    for phase in ("screen", "replicate", "bearings"):
        audit = root / "audit" / f"{phase}.json"
        if audit.exists():
            record = read(audit)
            source = root / "freeze.json" if phase == "screen" else root / phase / "summary.json"
            if not record["verified"] or record["source"] != fingerprint(source):
                raise ValueError(f"Stale posture audit for {phase}")
            result.setdefault("audit", {})[phase] = record
    if (root / "movies.json").is_file():
        from .film_arrivals import first_hits
        from .film_release import attach as attach_release
        from .film_signals import attach
        from .posture_film import validate_clips

        if "replicate" not in result.get("audit", {}):
            raise ValueError("Check independent posture evidence before releasing movies")
        result["movies"] = validate_clips(root, result["replicate"])
        result["timing"] = first_hits(root, result["replicate"], result["movies"])
        attach(result)
        attach_release(root, result)
        if (root / "highlights.json").exists():
            from .highlights import validate

            result["highlights"] = validate(root.parent)
    return result


def progress(data):
    """Report the simulation process separately from concurrent language-model work."""
    phases = [k for k in SPLITS if k in data]
    yield "### Additional Ant videos"
    yield (
        "Completed stages include "
        + ", ".join(phases)
        + ". See the [posture tests](experiments/ant-posture/experiment.md) and [criteria](ant-posture-protocol.md)."
    )
    yield resource_table(data["machine"])
    yield "Device totals include concurrent local language work. The Ant simulator and deterministic actor use CPU."


def resource_table(metrics):
    """Keep process and entire machine loads distinct for the added hold experiments."""
    rows = [
        "| Stage | CPU | RAM | GPU | VRAM | Simulation CPU | Simulation RAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, m in metrics.items():
        values = [m[k] for k in ("cpu", "ram", "gpu", "vram")] + [
            m["worker"][k] for k in ("cpu", "ram")
        ]
        rows.append(
            f"| {phase} | " + " | ".join("—" if v is None else f"{v:.2f}%" for v in values) + " |"
        )
    return "\n".join(rows)


def level(c):
    """Explicitly identify intervention outside the original scalar range."""
    note = " above" if c["above"] else " below" if c["below"] else ""
    return f"{c['value']:.3f}{note}"


def summary(r, data):
    """Both the paper and the experiment notebook are rebuilt from verified records."""
    from .evidence_notes import example_note

    name = "More Ant interventions and changes in posture"
    r.md.append("## " + name)
    r.typ.append("#pagebreak()\n= " + name)
    example_note(r, data)
    r.text(
        "One leftward lead came from the earlier Ant screen. The other comparisons use a new screen. "
        "We exclude each of the three previously illustrated units. Torso tilt, the height of one "
        "foot and the clearance of the entire robot are separate quantities. Inversion is an adverse outcome."
    )
    p = data["pilot"]
    r.text(
        f"On {p['starts']} new pilot starts, identity reinsertion in each of {p['identity_layers']} "
        f"hidden layers left the full motor sequence and trajectory unchanged. The largest absolute "
        f"discrepancy between analytic kinematics and MuJoCo pose transformations was {p['geometry_error']:.2e}."
    )
    if not (s := data.get("screen")):
        return
    r.text(
        f"The new screen included {s['conditions']:,} start, unit and level combinations. "
        f"{s['stable']:.1%} stayed healthy and upright. Identical levels shared a trajectory. "
        "Above and below refer to the scalar range in the discovery sample. Full trips can have larger peaks. "
        "The signed discovery mean and sample standard deviation describe the selection data only."
    )
    r.table(
        ["Outcome", "Unit", "Level", "Value", "Mean", "SD", "Upright and healthy"],
        [
            [
                label(c),
                unit(c),
                c["level"],
                level(c),
                f"{c['screen_mean']:+.3f}",
                f"{c['screen_sd']:.3f}",
                f"{c['stable']:.1%}",
            ]
            for c in s["chosen"]
        ],
    )
    if not (test := data.get("replicate")):
        return
    rows = test["outcomes"]
    n = test["n"]
    passed = sum(row["passed"] for row in rows)
    r.text(
        f"Of {len(rows)} distinct additional neurons, {passed} cleared all their gates on {n} fresh paired starts "
        f"with target directions within 15 degrees of +x. We recorded {test['arms']} arms per start. "
        "Positive means change in the specified direction. The left shift, clearance, foot lift and change in "
        "torso height use simulator units. Tilt and hip angle use degrees. Inversion is the fraction of decision "
        "poses with the local up axis pointing below horizontal. It is an adverse change. Arrival includes recovery."
    )
    r.table(
        ["Outcome", "Mean change", "95% low", "95% high", "Upright and healthy", "Arrived", "Passed"],
        [
            [
                label(row["candidate"]),
                f"{row['tests'][0]['mean']:+.3f}",
                *[f"{v:+.3f}" for v in row["tests"][0]["ci"]],
                f"{row['stable']:.1%}",
                f"{row['arms']['full']['arrival']:.1%}",
                "Yes" if row["passed"] else "No",
            ]
            for row in rows
        ],
    )
    r.text(
        "One-sided lower bounds use 10,000 paired whole-start draws and a tail of 0.05 divided by "
        "21. The first must exceed the specified cutoff. The other two must exceed zero. "
        "A positive result also requires the stability rule for all measures except inversion. "
        "Separate 95% intervals are descriptive. All results concern one policy and one simulator."
    )
    r.table(
        ["Outcome", "Cutoff", "vs original", "vs peers", "vs random", "Positive starts"],
        [
            [
                label(row["candidate"]),
                f"{row['tests'][0]['threshold']:.3f}",
                *[f"{a['lower']:+.3f}" for a in row["tests"]],
                f"{row['tests'][0]['positive']:.1%}",
            ]
            for row in rows
        ],
    )
    r.typ.append("#pagebreak()\n== Intervention dose and other changes")
    r.md.append("### Intervention dose and other changes")
    r.text(
        "The entries below are mean changes relative to the original. A pulse affects one decision. "
        "The halfway intervention moves the current scalar halfway to its assigned value each time. "
        "Peer and random entries average their eight draws within start. The random comparison "
        "uses the signed change from the full edit in a fixed Gaussian direction."
    )
    r.table(
        ["Outcome", "Identity", "Pulse", "Half", "Full", "Peer", "Random"],
        [
            [
                label(row["candidate"]),
                *[
                    f"{row['arms'][k]['value'] - row['arms']['original']['value']:+.3f}"
                    for k in ("sham", "pulse", "half", "full", "peer", "random")
                ],
            ]
            for row in rows
        ],
    )
    r.text(
        "Mean change for each of the seven measures under each full intervention. "
        "Read down a column. Measurement units differ, so magnitudes across columns are not comparable. "
        "Multiple nonzero effects limit functional interpretation."
    )
    r.table(
        ["Unit", "Left", "Foot", "Lower", "Lean", "Clear", "Hip", "Invert"],
        [
            [unit(row["candidate"]), *[f"{v:+.3f}" for v in changes]]
            for changes, row in zip(test["mean_effects"], rows, strict=True)
        ],
    )
    r.text(
        "Support measures the mean fraction of edited steps where any coordinate in the selected "
        "layer lies outside its sampled discovery range. It can be high even for an intervention within "
        "the selected scalar's range. Matching length cannot ensure typical neural activity. "
        "Dose is the mean across trips of the root mean square activation change during the actual hold."
    )
    r.table(
        ["Outcome", "Identity", "Full", "Peer", "Random", "Full dose"],
        [
            [
                label(row["candidate"]),
                *[f"{row['arms'][k]['outside']:.1%}" for k in ("sham", "full", "peer", "random")],
                f"{row['arms']['full']['rms']:.3f}",
            ]
            for row in rows
        ],
    )
    if general := data.get("bearings"):
        r.text(
            f"Exploratory generalization to {general['n']} starts with bearings across the entire circle. "
            "The goal distance and hold levels stay fixed. These checks use the original and the seven "
            "full interventions. The screen and replication decision do not use these results."
        )
        r.table(
            ["Outcome", "Mean change", "95% low", "95% high", "Upright and healthy", "Arrived"],
            [
                [
                    label(row["candidate"]),
                    f"{row['tests'][0]['mean']:+.3f}",
                    *[f"{v:+.3f}" for v in row["tests"][0]["ci"]],
                    f"{row['stable']:.1%}",
                    f"{row['arms']['full']['arrival']:.1%}",
                ]
                for row in general["outcomes"]
            ],
        )
        r.text(
            "The lowered torso and hip change retained clear effects across directions. The tilt "
            "weakened. The intervals for foot height and lateral travel crossed zero. These averages "
            "can mask effects of opposite sign at different bearings. The increase in one foot's "
            "height near the tested direction came with lower peak clearance of the whole body. "
            "The hip intervention also lowered the torso. Assigning each neuron a unique purpose "
            "would go beyond these measurements."
        )
    if verification := data.get("audit", {}).get("replicate"):
        r.text(
            f"Independent replay measured {verification['kinematic_samples']:,} positions, including any repeated endpoints, "
            f"across {verification['arms']:,} arms. The maximum absolute difference in the physical summaries was "
            f"{verification['max_motion_error']:.3g}. The audit recomputed the paired bounds directly from the resampled starts."
        )
