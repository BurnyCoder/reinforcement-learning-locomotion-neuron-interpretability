"""Read the controller signals recorded with each of the three Ant movie branches.

Only the first decision compares identical inputs. The orange trajectory keeps
its own observations while the intervention replaces one scalar each time.
See src/sustained/simulate.py and reports/ant-posture-protocol.md.
"""

from pathlib import Path

import numpy as np

from locomotion.ant import ACTION_NAMES
from locomotion.freeze import fingerprint
from locomotion.runtime import read
from sustained.design import HOLD, WARM


def signals(trace, slot, candidate):
    """Use the pre-patch recording on the held branch, never an unused placeholder."""
    held, random = f"full{slot}", f"random{slot}"
    frames = []
    for arm in ("original", random, held):
        if not np.array_equal(trace[arm + "_state"][0], trace["warm"][-1]):
            raise ValueError("The first commands require a common body state")
        commands = trace[arm + "_actions"][:HOLD]
        if commands.shape != (HOLD, len(ACTION_NAMES)) or not np.all(np.abs(commands) <= 1):
            raise ValueError("Missing or out-of-range commands")
        frames.append(commands.astype(float))
    before = trace[held + "_original"].astype(float)
    dose = trace[held + "_dose"]
    level = float(candidate["value"])
    if (
        before.shape != (HOLD,)
        or dose.shape != (HOLD,)
        or not np.all(np.isfinite(before))
        or not np.isfinite(level)
        or not np.all(before >= 0)
        or not np.allclose(before + dose, level, rtol=0, atol=1e-6)
        or before[0] != trace[random + "_original"][0]
    ):
        raise ValueError("Inconsistent measured response and forced activation")
    # Keep the original perturbation tolerance from src/sustained/simulate.py.
    for arm in (random, held):
        norm = trace[arm + "_magnitude"]
        if norm.shape != dose.shape or not np.allclose(norm, np.abs(dose), atol=5e-6, rtol=3e-6):
            raise ValueError("Hidden edit lengths do not match")
    return {
        "start": WARM,
        "before": before.tolist(),
        "level": level,
        "motors": list(ACTION_NAMES),
        "largest": int(np.argmax(np.abs(frames[2][0] - frames[0][0]))),
        "commands": np.stack(frames).tolist(),
    }


def biggest_changes(root, report):
    """Count first-command changes on every matched start, independent of clip choice."""
    # The public study summary omits the already verified per-start hashes.
    # Read the complete manifest so the standalone exporter checks them too.
    hashes = read(root / "summary.json")["hashes"]
    changes = []
    for i in range(report["n"]):
        path = root / f"{i:03}.npz"
        if fingerprint(path) != hashes[path.name]:
            raise ValueError("First decision source changed")
        with np.load(path, allow_pickle=False) as t:
            ref = t["original_actions"][0].astype(float)
            directions = []
            for j in range(len(report["outcomes"])):
                if not np.array_equal(t[f"full{j}_state"][0], t["original_state"][0]):
                    raise ValueError("Cannot compare unequal starting poses")
                directions.append(t[f"full{j}_actions"][0] - ref)
            changes.append(directions)
    magnitude = np.abs(np.stack(changes))
    if not np.isfinite(magnitude).all() or np.any(magnitude.max(axis=2) == 0):
        raise ValueError("No unique motor signal to report for a zero or invalid edit")
    # Equal nonzero shifts use actuator order. Do not assign zero changes a winner.
    return magnitude.argmax(axis=2)


def attach(study):
    """Verify source bytes before adding the readout to an in-memory copy of each clip."""
    folder = Path(study["movies"][0]["path"]).parent
    largest = biggest_changes(folder, study["replicate"])
    for slot, (row, clip) in enumerate(
        zip(study["replicate"]["outcomes"], study["movies"], strict=True)
    ):
        c = row["candidate"]
        path = Path(clip["path"])
        if (
            c["index"] != clip["index"]
            or path.stem != f"{clip['start']:03}"
            or fingerprint(path) != clip["digest"]
        ):
            raise ValueError("Wrong filmed neuron or starting state")
        with np.load(path, allow_pickle=False) as trace:
            record = signals(trace, slot, c)
        if path.parent != folder or largest[clip["start"], slot] != record["largest"]:
            raise ValueError("Filmed motor and full panel disagree")
        record["counts"] = np.bincount(largest[:, slot], minlength=len(ACTION_NAMES)).tolist()
        clip["signals"] = record


def first_command(record):
    """Select the largest absolute command change at the shared pose, with its sign."""
    m = record["largest"]
    name = record["motors"][m].replace("_", " ")
    ref, control, edit = [arm[0][m] for arm in record["commands"]]
    counts = record["counts"]
    return (
        f"**First edited decision.** The neuron output changed from {record['before'][0]:.2f} to {record['level']:.2f}. "
        f"The largest motor change was at {name}. Its command was {ref:+.2f} in teal, "
        f"{control:+.2f} in purple and {edit:+.2f} in orange. "
        f"This motor changed most on {counts[m]} of {sum(counts)} starts."
    )


def describe(r, rows):
    """Make the video annotations available to readers of the paper without a player."""
    table = []
    zeros = 0
    for row in rows:
        c = row["candidate"]
        record = row["clip"]["signals"]
        m = record["largest"]
        zeros += not any(record["before"])
        table.append(
            [
                f"L{c['layer']} U{c['unit']}",
                f"{record['before'][0]:.2f}",
                f"{record['level']:.2f}",
                record["motors"][m].replace("_", " "),
                *(f"{arm[0][m]:+.3f}" for arm in record["commands"]),
            ]
        )
    r.section("The first command in each filmed Ant trial")
    r.text(
        "Each row uses one illustrated start. Before and Held are the computed and forced outputs of the neuron. "
        "We show the motor with the largest absolute command difference between Held and Original at that decision, "
        "using the first motor in model order for ties. Random uses that same motor from the filmed random direction. "
        "Each command lies between −1 and +1. It is a drive signal and does not specify a joint angle."
    )
    r.table(["Neuron", "Before", "Held", "Motor", "Original", "Random", "Edited"], table)
    from .command_strip import caption, interpretation

    r.md.append("![Largest motor changes](../docs/film-commands.svg)\n\n" + caption())
    r.typ.append(f'#figure(image("../docs/film-commands.svg",width:100%),caption:[{caption()}])')
    r.text(interpretation(rows))
    r.text(
        f"In {zeros} of {len(rows)} examples, the response computed on the edited trajectory was zero "
        "before every overwrite. This describes the feedback states reached under the hold. "
        "Only the first decision compares identical inputs. The largest initial change may occur on a different leg "
        "from the measured movement. The table is a post hoc description of filmed starts and does not identify a unique path."
    )
