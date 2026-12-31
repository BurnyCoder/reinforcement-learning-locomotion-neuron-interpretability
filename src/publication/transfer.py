"""Offline accounting and per-neuron extracts for all six transfer policies.

Only completed records become estimates. A failed gate and a missing result
remain distinct. Quantities with different units never enter a pooled effect.
"""

import hashlib
from collections import defaultdict

from locomotion.runtime import read

NAMES = {
    "car-ars": "MountainCar ARS",
    "car-ppo": "MountainCar PPO",
    "pointmass": "PointMass",
    "swimmer": "Swimmer",
    "hopper": "Hopper",
    "walker": "BipedalWalker",
}
TRIALS = ("pilot", "controls", "discovery", "validation", "test")


def _record(file):
    return read(file) if file.is_file() else {}


def statuses(results):
    """The actual released tensors supply every transfer denominator."""
    source = results / "sources/transfer.json"
    if not source.is_file():
        return []
    entries = read(source)
    if [v["key"] for v in entries] != list(NAMES):
        raise ValueError("Unrecognized policy sequence")
    return [agent(results / "transfer" / v["key"], v) for v in entries]


def _phase(row):
    """Never infer success from the existence of files alone."""
    if row["failed"]:
        return "Review " + row["failed"]
    if row["completed"]:
        return "Neuron study complete"
    if row["judged"]:
        return "Reading" if row["judged"] < 2 * row["n"] else "Checking results"
    if "test" in row["trials"]:
        return "Held-out comparisons"
    if row["locked"]:
        return "Inputs frozen"
    if row["calibration"]:
        return "Reader checked"
    if row["writer"]["count"]:
        return "Writing"
    if row["inventory"]:
        return "Rules fitted"
    for phase in reversed(TRIALS):
        if phase in row["trials"]:
            return phase.capitalize() + " complete"
    return "Awaiting pilot"


def agent(root, spec):
    """Collect a compact summary without needing simulator packages or a running server."""
    from .ledger import AGENTS, machine, reader_timing, samples, writer_stats
    from .usage import interval

    key = spec["key"]
    name = NAMES[key]
    widths = spec["widths"][1:-1]
    n = sum(widths)
    if n != AGENTS[name]:
        raise ValueError("Unexpected transfer width")
    trials = {}
    failed = None
    for phase in TRIALS:
        trial = _record(root / phase / "summary.json")
        if not trial.get("complete"):
            continue
        if trial["key"] != key or trial["stage"] != phase or trial["widths"] != widths:
            raise ValueError("Mismatched transfer trial")
        trials[phase] = {
            "metrics": trial["summary"],
            "contrast": trial.get("contrast"),
            "pass": trial["pass"],
        }
        receipt = _record(root / f"audit/{phase}.json")
        if receipt:
            digest = hashlib.sha256(
                (root / phase / "summary.json").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            if not (
                receipt["verified"]
                and receipt["key"] == key
                and receipt["stage"] == phase
                and receipt["summary_sha256_lf"] == digest
            ):
                raise ValueError(f"Stale {key} {phase} audit")
            trials[phase]["audit"] = receipt
        if not trial["pass"]:
            failed = phase
    rules = _record(root / "rules/summary.json")
    edits = _record(root / "edits/test/summary.json")
    calibration = _record(root / "language/calibrate/calibration.json").get("summary")
    judged = sorted(root.glob("language/judge/????/choices.json"))
    lang = _record(root / "language/summary.json")
    score = _record(root / "score/summary.json")
    if len(judged) > 2 * n:
        raise ValueError("Unexpected reader count")
    for record in (rules, edits, score, lang):
        if record and (record["key"] != key or record.get("widths", widths) != widths):
            raise ValueError("Incompatible transfer results")
    locked = (root / "freeze.json").is_file()
    completed = bool(
        locked
        and all(phase in trials for phase in TRIALS)
        and not failed
        and all(x.get("complete") for x in (score, edits, rules, lang))
        and lang.get("replay_verified")
        and len(judged) == 2 * n
    )
    by_phase = defaultdict(list)
    for m in samples(root):
        by_phase[m["run"]].append(m)
    row = {
        "key": key,
        "name": name,
        "widths": widths,
        "n": n,
        "architecture": spec["widths"],
        "model": spec["model"],
        "revision": spec["revision"],
        "algorithm": spec["algorithm"].upper(),
        "trained_steps": spec["timesteps"],
        "seed": spec["seed"],
        "sb3": spec["sb3"],
        "inventory": n if rules.get("complete") else 0,
        "varying": rules.get("varying"),
        "trials": trials,
        "failed": failed,
        "calibration": calibration,
        "judged": len(judged),
        "writer": writer_stats(root, n),
        "timing": reader_timing(judged, 2 * n),
        "locked": locked,
        "rules_scored": bool(score.get("complete")),
        "language_scored": bool(lang.get("complete")),
        "matches": edits.get("matched"),
        "budget": edits.get("planned"),
        "completed": completed,
        "resources": {k: machine(v) for k, v in by_phase.items()},
        "timers": [interval(read(f)) for f in sorted((root / "timers").glob("*.json"))],
    }
    row["phase"] = _phase(row)
    return row


def response_rule(tree, mean, sd, names):
    """Display the native activation at each leaf on its original scale."""
    if tree is None:
        if sd:
            raise ValueError("Missing tree for varying neuron")
        return f"activation = {float(mean)}"

    def visit(i, prefix):
        left = tree["left"][i]
        if left < 0:
            yield f"{prefix}activation = {mean + sd * tree['value'][i]}"
            return
        yield f"{prefix}if {names[tree['feature'][i]]} <= {tree['threshold'][i]}"
        yield from visit(left, prefix + "  ")
        yield prefix + "else"
        yield from visit(tree["right"][i], prefix + "  ")

    return "\n".join(visit(0, ""))


def progress(rows):
    """Maintain the workload table and split whole-machine observations by command."""
    phase = "| Later policy | Stage | Rules | Qwen | Gemma | Matched starts |\n| --- | --- | ---: | ---: | ---: | ---: |"
    data = []
    timing = []
    windows = []
    for row in rows:
        n = row["n"]
        matches = "—" if row["matches"] is None else f"{row['matches']}/{row['budget']}"
        name = row["name"]
        for w in row.get("timers", []):
            gpu = f"{w['gpu']:.1f}%" if w["gpu"] is not None else f"invalid ({w['invalid']})"
            for label, job in w["work"].items():
                windows.append(
                    f"| {name} | {label} | {w['start'][:19]} | {w['elapsed']:.1f} | {gpu} | "
                    f"{w['vram']:.1f}% | {job['cpu']:.1f}% | {job['ram']:.1f}% |"
                )
        phase += (
            f"\n| {name} | {row['phase']} | {row['inventory']}/{n} | "
            f"{row['writer']['count']}/{2 * n} | {row['judged']}/{2 * n} | {matches} |"
        )
        if 0 < row["writer"]["count"] < 2 * n:
            timing.append(
                f"{name} has about {row['writer']['eta_hours']:.2f} hours of Qwen calls left at the recent rate."
            )
        if row["timing"] and row["judged"] < 2 * n:
            timing.append(
                f"{name} has about {row['timing']['remaining_hours']:.2f} hours of Gemma calls left at the recent rate."
            )
        for stage, m in row["resources"].items():
            stats = [f"{m[f]:.1f}%" if m[f] is not None else "—" for f in ("cpu", "ram", "gpu", "vram")]
            for f in ("cpu", "ram"):
                v = m["worker"][f]
                stats.append(f"{v:.2f}%" if v is not None else "—")
            data.append(f"| {name} | {stage} | {m['samples']} | " + " | ".join(stats) + " |")
    yield phase
    yield (
        "Rules count native neurons. Language counts include a second panel with rotated "
        "responses and constant placeholders. Matches refer to held-out interventions. A dash means "
        "the measurement is unavailable. See the [run matrix](runs.md) for phase order."
    )
    yield from timing
    if windows:
        yield (
            "The Windows samples below isolate the dedicated model runner’s busiest GPU engine "
            "over the entire interval and its mean dedicated video allocation. CPU covers the "
            "local model server, runner and client as a share of total capacity. RAM is the sum "
            "of their working sets at the end and can count shared pages twice. An invalid GPU "
            "timer suppresses utilization for the window. The count in parentheses records how many failed."
        )
        yield (
            "| Controller | Phase | UTC start | Seconds | GPU | VRAM | CPU | RAM |\n"
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(windows)
        )
    if data:
        yield (
            "Whole-computer means by transfer phase include other programs and concurrent runs. "
            "Worker means cover the stage process and its descendants. They exclude the separate "
            "inference server. Worker CPU samples require unchanged process membership. Working "
            "sets can include shared pages. A short phase can lack any eligible interval."
        )
        yield (
            "| Controller | Phase | Samples | CPU | RAM | GPU | VRAM | Worker CPU | Worker RAM |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(data)
        )


def inventory(root, status, score, edits, lang):
    """Join by layer and actual unit ID with all constant placeholders preserved."""
    if not status["inventory"]:
        return []
    writer = _record(root / "language/frozen.json").get("entries", [])
    text_units = read(root / "language/units.json")["units"] if lang else []
    rhs = score.get("units", [])
    swaps = edits.get("units", [])
    selected = {(r["layer"], r["unit"]) for r in edits.get("candidates", [])}
    n = status["n"]
    for values, expected in ((writer, 2 * n), (text_units, 2 * n), (rhs, n), (swaps, n)):
        if values and len(values) != expected:
            raise ValueError("Incomplete transfer inventory")
    rows = []
    for i, w in enumerate(status["widths"]):
        layer = read(root / f"rules/layer-{i}.json")
        if len(layer["rules"]) != w:
            raise ValueError("Incomplete transfer layer")
        for j, tree in enumerate(layer["rules"]):
            k = len(rows)
            mu, sd = layer["mean"][j], layer["std"][j]
            rec = {
                "layer": i,
                "unit": j,
                "mean": mu,
                "std": sd,
                "positive": layer["positive"][j],
                "rule": response_rule(tree, mu, sd, layer["fields"]),
                "formula": layer["formulas"][j]["formula"],
                "selected": (i, j) in selected,
            }
            if writer:
                if writer[k]["target"] != k:
                    raise ValueError("Unordered descriptions")
                rec["description"] = writer[k]["description"]
            if rhs:
                if (rhs[k]["layer"], rhs[k]["unit"]) != (i, j):
                    raise ValueError("Unordered rules")
                rec["skill"] = rhs[k]["test_skill"]
            if text_units:
                if text_units[k]["target"] != k:
                    raise ValueError("Unordered reader results")
                rec["language"] = text_units[k]
            if swaps:
                rec["swap"] = swaps[k]
            rows.append(rec)
    return rows


def pilot_example(folder, fitted):
    """Trace the first pilot at its actual sample times. Only test starts supply scores."""
    import numpy as np

    from locomotion.freeze import fingerprint

    from .heldout import tree_response

    path = folder / "pilot/sample.npz"
    pilot = read(path.with_name("summary.json"))
    if fingerprint(path) != pilot["sample_digest"]:
        raise ValueError("Changed pilot display sample")
    widths = pilot["widths"]
    with np.load(path) as a:
        rows = np.flatnonzero(a["start"] == 0)
        obs = a["obs"][rows]
        hidden = np.column_stack([a[f"h{i}"][rows] for i in range(len(widths))])
        result = {
            "frame": a["frame"][rows].tolist(),
            "obs": obs.tolist(),
            "hidden": hidden.tolist(),
            "action": a["action"][rows].tolist(),
            "fields": pilot["fields"],
        }
    if fitted:
        preds = []
        for i in range(len(widths)):
            layer = read(folder / f"rules/layer-{i}.json")
            for j, tree in enumerate(layer["rules"]):
                y = tree_response(tree, obs) if tree else np.zeros(len(obs))
                preds.append(y * layer["std"][j] + layer["mean"][j])
        result["pred"] = np.column_stack(preds).tolist()
    return result


def attach(root, data):
    """Prepare browser evidence without adding control rows to the neuron count."""
    output = []
    for row in data["ledger"].get("transfer", []):
        folder = root.parent / "transfer" / row["key"]
        score = _record(folder / "score/summary.json")
        edits = _record(folder / "edits/test/summary.json")
        language = _record(folder / "language/summary.json")
        details = {"key": row["key"], "units": inventory(folder, row, score, edits, language)}
        if row["rules_scored"]:
            details.update(primary=score["primary"], secondary=score["secondary"])
        if "pilot" in row["trials"]:
            from .transfer_motion import paths

            details["example"] = pilot_example(folder, bool(row["inventory"]))
            details["motion"] = paths(folder, details["example"]["frame"])
        if row["language_scored"]:
            details["language"] = language
        if edits.get("complete"):
            details["candidates"] = edits["candidates"]
            details["identical"] = edits.get("identical_fraction")
            if row["key"] in ("car-ars", "car-ppo") and edits.get("matched"):
                from .velocity_claims import evaluate

                details["velocity"] = evaluate(folder, edits)
        output.append(details)
    data["transfer"] = output


def sections(data):
    """Include release links and only measured outcomes in the manuscript."""
    from .heldout import Results
    from .transfer_tables import describe

    rows = data["ledger"].get("transfer", [])
    if not rows:
        return [], []
    result = Results()
    result.md.append("## Transfer to other policies")
    if any(row["trials"] for row in rows):
        result.typ.append("#pagebreak()\n= Transfer to other policies")
        result.text(
            "These are descriptive tests on different controllers and tasks. A transfer swap "
            "copies one response from another state of the same intact trip. The command projection "
            "measures the component of the change along the direction to the donor command. "
            "The distance to that command can increase even for a positive projection. The controller continues "
            "from the recipient's unchanged physical state. This quantity has different units from "
            "the Ant displacement. Intervals use whole starts."
        )
    if any(item.get("primary") for item in data["transfer"]):
        from .compare_plot import CAPTION, overview

        result.md.append(f"![{CAPTION}](../docs/policies.svg)\n\n{CAPTION}")
        result.typ.append(f'#figure(image("../docs/policies.svg",width:100%),caption:[{CAPTION}])')
        overview(result, data)
    for row, detail in zip(rows, data["transfer"], strict=True):
        if row["key"] != detail["key"]:
            raise ValueError("Mixed transfer tables")
        link = f"https://huggingface.co/{row['model']}/tree/{row['revision']}"
        result.md.append(f"[{row['name']}]({link}) · {row['phase']}")
        if row["trials"]:
            describe(result, row, detail)
    if circuit := data["ledger"].get("ars_circuit"):
        from .ars_report import describe as explain_circuit

        explain_circuit(result, circuit)
    return result.md, result.typ
