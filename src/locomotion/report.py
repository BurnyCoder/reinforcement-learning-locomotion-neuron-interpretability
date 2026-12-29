"""Render the dashboard, Markdown summary and manuscript from archived data only.

A pre-run report must work even before the simulator dependencies are installed.
"""

import json
import shutil
import subprocess
from pathlib import Path
from datetime import datetime, timezone


def _write(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(text + "\n", encoding="utf-8")
    pending.replace(path)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def example(path):
    """First nontrivial pilot trip by index, whether it succeeds or fails."""
    import numpy as np
    from .ant import OBS_NAMES, ACTION_NAMES

    for p in sorted(path.glob("????.npz")):
        with np.load(p) as rec:
            n = len(rec["action"])
            if n < 2:
                continue
            frames = np.linspace(0, n - 1, min(n, 48)).round().astype(int)
            data = {k: rec[k][frames].astype(float).round(6).tolist() for k in ("obs", "action", "xy")}
            return dict(
                id=int(p.stem),
                frames=frames.tolist(),
                **data,
                goal=rec["goal"].tolist(),
                h=rec["h"][frames].reshape(len(frames), -1).astype(float).round(5).tolist(),
                names=OBS_NAMES,
                motors=ACTION_NAMES,
            )


def steering_example(directory):
    """Use a fixed index to avoid selecting the most impressive intervention."""
    import numpy as np

    with np.load(directory / "start_000.npz") as data:
        arm = data["arm"]
        index = int(np.flatnonzero(arm == "swap")[0])
        layer, unit = int(data["layer"][index]), int(data["unit"][index])
        matched = (data["layer"] == layer) & (data["unit"] == unit)
        other = int(np.flatnonzero(matched & (arm == "random"))[0])
        paths = data["xy"][0]
        goal, donor = data["goals"]
        return dict(
            layer=layer,
            unit=unit,
            goal=goal.tolist(),
            donor=donor.tolist(),
            original=paths[0].tolist(),
            edited=paths[index].tolist(),
            random=paths[other].tolist(),
        )


def _pilot_summary(data):
    names = {
        "actor": "Original policy",
        "zero": "Zero commands",
        "random": "Random commands",
        "shuffled": "Wrong target",
    }
    title = f"Engineering pilot · {data['starts']} starts"
    text = "Exploratory replay checks only. These starts are excluded from the final tests."
    rows = []
    for arm, label in names.items():
        stats = data["metrics"][arm]
        rows.append(
            [label, f"{data['success'][arm]:.1%}", f"{stats['steps']:.1f}", f"{stats['progress']:.3f}"]
        )
    lo, hi = data["ci"]
    effect = (
        f"Paired difference in arrival rate between the original and wrong-target conditions "
        f"{100 * data['gain']:+.1f} percentage points (95% bootstrap interval "
        f"{100 * lo:+.1f} to {100 * hi:+.1f}). Starts already at the target: {data['time_zero']}. "
        "The interval is approximate because each goal is reused for another trial's control. "
        f"Wall time {data['elapsed']:.1f} s. Maximum motor discrepancy on the reference reset "
        f"{data['max_action_error']:.3g}."
    )
    headers = ["Condition", "Arrived", "Mean steps", "Progress"]
    table = "| " + " | ".join(headers) + " |\n| --- | ---: | ---: | ---: |\n"
    md = table + "\n".join("| " + " | ".join(row) + " |" for row in rows)
    typ = (
        "#table(columns: (2fr, 1fr, 1fr, 1fr),\n"
        + ", ".join("[" + s + "]" for row in [headers, *rows] for s in row)
        + ")"
    )
    return title, [text, md, effect], [text, typ, effect]


def _discovery(root, units):
    """Reconstruct candidate effect sizes from every paired discovery replay."""
    path = root / "steering/discovery/summary.json"
    if not path.exists():
        return []
    summary = _read(path)
    if not summary["complete"]:
        return []
    candidates = summary["candidates"]
    lines = [
        f"The discovery screen selected {len(candidates)} candidates on {summary['starts']} "
        "paired starts. Each estimate uses the same data that selected its layer maximum. "
        "These magnitudes are optimistically selected and require fresh controls."
    ]
    for candidate in candidates:
        layer, unit = candidate["layer"], candidate["unit"]
        effect = units[256 * layer + unit]["swap"]
        if abs(candidate["discovery_d5"] - effect) > 1e-10:
            raise ValueError("Archived candidate does not match replayed discovery measurements")
        lines.append(f"Layer {layer}, neuron {unit}. Mean signed shift {effect:+.6f} simulator units.")
    lines.append(
        f"Across discovery starts the whole-layer pulse averaged {summary['whole_layer_d5']:+.6f} "
        f"and the sustained goal change averaged {summary['whole_goal_d5']:+.6f}. "
        "This short horizon may be insensitive to turning. Indices start at zero."
    )
    return lines


def reference_notes(folder):
    """Reconcile both simulator builds and regenerate the reference comparison."""
    versions = [_read(file) for file in sorted(folder.glob("comparison-*.json"))]
    if not versions:
        return []
    primary = versions[0]
    for other in versions[1:]:
        for field in ("fixed", "independent", "coupled", "wrapper", "source_revision", "policy"):
            if other[field] != primary[field]:
                raise ValueError(f"Different reference results for {field}")
    fixed = primary["fixed"]
    old, new = fixed["original"], fixed["corrected"]
    gyms = " and ".join(row["gymnasium"] for row in versions)
    lines = [
        (
            f"Reference comparison with Stable-Baselines3 {primary['sb3']} and Gymnasium {gyms}. "
            f"On {new['decisions']:,} archived decisions the historical NumPy actor exceeded "
            f"{primary['tolerance']:.0e} on {old['outside']} decisions, with maximum error {old['max_abs']:.6g}. "
            f"With PyTorch the largest discrepancy across {new['motor_values']:,} motor values "
            f"was {new['max_abs']:.6g}. Maximum hidden-layer error was {fixed['hidden_max_abs']:.6g}."
        )
    ]
    for variant, caption in (
        ("coupled", "Original shared seed"),
        ("independent", "Separate body and goal seeds"),
    ):
        rows = primary[variant]
        lines.append(
            f"{caption}. {sum(r['first_hit'] for r in rows)} of {len(rows)} starts reached their target. "
            f"Across {sum(r['steps'] for r in rows):,} decisions, the maximum action discrepancy "
            f"was {max(r['max_abs'] for r in rows):.6g}. Exact moving-state replay passed "
            f"on {sum(r['branch'] for r in rows)} starts and Farama replaced "
            f"{sum(r['goal_replaced'] for r in rows)} goals after a step."
        )
    lines.append(
        "The two seed designs reuse body states. The simulator versions repeat the same cases. "
        "Rewards and joint states matched through first hit or timeout. At arrival the adapter "
        "kept the scored destination while Farama supplied a new one. These are engineering checks "
        f"on PyTorch {primary['torch']} and MuJoCo {primary['mujoco']}."
    )
    download = folder / "hub-download.json"
    if download.is_file():
        result = _read(download)["check"]
        replay = result["replay"]
        lines.append(
            f"The downloaded SafeTensors actor was compared separately on the corrected pilot. "
            f"Across {result['decisions']:,} decisions ({result['motors']:,} commands) the maximum "
            f"absolute error was {result['max_absolute_error']:.6g}. The standalone replay ended "
            f"after {replay['steps']} decisions at distance {replay['end_distance']:.4f}."
        )
    return lines


def render(base: Path):
    """No simulation, parameter fitting or network calls during publication."""
    root = base / "results/ant-sb3"
    reports = base / "reports"
    stage = "Awaiting the Ant pilot"
    md = ["The corrected replay is pending. See the [numerical correction](amendment-01.md)."]
    typ = ["The corrected replay is pending. Historical approximate results are excluded."]
    data = {}
    for name, file in (
        ("pilot", "pilot/summary"),
        ("rules", "rules/summary"),
        ("test", "test/summary"),
        ("language", "language/summary"),
        ("secondary", "secondary/summary"),
        ("status", "status"),
    ):
        f = root / (file + ".json")
        if f.is_file():
            data[name] = _read(f)
    if "pilot" in data:
        stage, md, typ = _pilot_summary(data["pilot"])
        trace = example(root / "pilot/trips")
        if trace:
            data["example"] = trace
    reference = reference_notes(base / "results/reference")
    if reference:
        md.extend(reference)
        md.append("[Reference runs and numerical correction](../docs/reference.md)")
        typ.extend(reference)
    for phase in ("test", "pilot"):
        directory = root / "steering" / phase
        if (directory / "summary.json").exists():
            steering = _read(directory / "summary.json")
            steering["example"] = steering_example(directory)
            data["steering"] = steering
            if phase == "test" and not steering["complete"]:
                continue
            checks = f"Paired {phase} replays across {steering['starts']} starts. No-change and whole-layer action checks passed."
            checks += (
                f" Tested {steering['units']} single-unit swaps per direction. "
                f"Mean signed displacement after five decisions was {steering['whole_layer_d5']:+.5f} "
                f"for the layer pulse and {steering['whole_goal_d5']:+.5f} for the sustained goal change. "
                "Positive values indicate movement toward the donor relative to the unchanged path."
            )
            md.append(checks)
            typ.append(checks)
            break
    if data.get("test", {}).get("complete"):
        stage = "Ant · held-out evaluation"
    data.update(stage=stage, updated=datetime.now(timezone.utc).isoformat())
    if "example" in data and "steering" in data:
        from .figures import render_figures

        render_figures(base, data)
    if (root / "rules/stats.npz").exists():
        from .inventory import inventory

        data["inventory"] = inventory(root)
        if data["inventory"]:
            units = data["inventory"]
            constant = sum(row["std"] == 0 for row in units)
            described = sum(bool(row["description"]) for row in units)
            screen = sum(row["swap"] is not None for row in units)
            note = (
                f"Discovery produced {len(units) - constant} varying responses and {constant} "
                f"constant responses. The paired discovery screen covers {screen} neurons. "
                f"Valid Qwen discovery descriptions available at this snapshot: {described} of {len(units)}. "
                "Pilot replies are excluded. Discovery effects are exploratory."
            )
            md.append(note)
            typ.append(note)
            notes = _discovery(root, units)
            md.extend(notes)
            typ.extend(notes)
            if not data.get("test", {}).get("complete"):
                stage = data["stage"] = "Ant discovery · exploratory"
    for folder, label in (("pilot", "llama.cpp"), ("pilot-ollama", "Ollama")):
        rows = [_read(file) for file in sorted((root / "language" / folder).glob("????.json"))]
        if rows:
            mean = sum(entry["seconds"] for entry in rows) / len(rows)
            complete = sum(entry["finish"] == "stop" for entry in rows)
            note = (
                f"Local Qwen 3.5 pilot via {label}. {complete} of {len(rows)} replies finished normally, "
                f"averaging {mean:.2f} seconds per call. Completion does not measure explanation accuracy."
            )
            md.append(note)
            typ.append(note)
    from publication.ledger import operating_notes, progress_table, rollup, update_history

    data["ledger"] = rollup(root)
    if data["ledger"]["inventory"]:
        update_history(reports / "progress.md", progress_table(data["ledger"]))
    for note in operating_notes(data["ledger"]):
        md.append(note)
        typ.append(note)
    if data["ledger"]["completed"]:
        stage = data["stage"] = "Ant · neuron comparisons complete"
    if data.get("test", {}).get("complete"):
        from publication.heldout import attach, evidence

        attach(root, data)
        section_md, section_typ = evidence(data)
        md.extend(section_md)
        typ.extend(section_typ)
        md.append(
            "[Natural trips](../results/ant-sb3/test/) · [All measured units](../docs/data.json) · "
            "[Frozen inputs](../results/ant-sb3/freeze.json)"
        )
    if (root / "steering/discovery/summary.json").is_file():
        from publication.responsiveness import describe, draw, read_curves

        data["response_curves"] = read_curves(root)
        for phase, values in data["response_curves"].items():
            draw(base / "docs", phase, values)
            path = f"../docs/goal-response-{phase}.png"
            note = describe(phase, values)
            md.extend([f"![Goal response over five decisions, {phase}]({path})", note])
            typ.append(f'#figure(image("{path}", width: 100%), caption: [{note}])')
    _write(
        base / "docs/data.json",
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
    )
    _write(
        reports / "summary.md",
        "\n\n".join(["# " + stage, *md, "[Design and interpretation](preregistration.md)"]),
    )
    _write(reports / "findings.typ", "\n\n".join(["*" + stage + "*", *typ]))
    src = reports / "paper.typ"
    if src.is_file():
        from publication import opening

        opening.render(base, root, data)
        if shutil.which("typst"):
            subprocess.run(["typst", "compile", "--root", str(base.resolve()), str(src),
                            str(src.with_suffix(".pdf"))], check=True)
        else:
            import typst

            typst.compile(str(src.resolve()), root=str(base.resolve()), output=str(src.with_suffix(".pdf")))
    print(stage)
