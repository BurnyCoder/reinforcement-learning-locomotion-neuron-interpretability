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
    rows = [
        "| Stage | CPU | RAM | GPU | VRAM | Simulation CPU | Simulation RAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, m in data["machine"].items():
        values = [m[k] for k in ("cpu", "ram", "gpu", "vram")] + [
            m["worker"][k] for k in ("cpu", "ram")
        ]
        rows.append(
            f"| {phase} | " + " | ".join("—" if v is None else f"{v:.2f}%" for v in values) + " |"
        )
    yield "\n".join(rows)
    yield "Device totals include concurrent local language work. The Ant simulator and deterministic actor use CPU."


def level(c):
    """Explicitly identify intervention outside the original scalar range."""
    note = " above" if c["above"] else " below" if c["below"] else ""
    return f"{c['value']:.3f}{note}"


def summary(r, data):
    """Both the paper and the experiment notebook are rebuilt from verified records."""
    name = "More Ant interventions and changes in posture"
    r.md.append("## " + name)
    r.typ.append("#pagebreak()\n= " + name)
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
        "Activation values marked above or below were outside the observed scalar range. "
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
