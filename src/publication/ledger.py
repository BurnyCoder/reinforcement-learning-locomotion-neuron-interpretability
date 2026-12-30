"""Offline accounting for saved work. A prompt or a decision is never a training seed."""

import json
from pathlib import Path
from statistics import mean

from locomotion.runtime import COUNT, read

from .usage import interval

# Planned actor widths in reports/runs.md, before independent archive qualification.
AGENTS = {
    "GoalReachAnt": 1024,
    "MountainCar ARS": 16,
    "MountainCar PPO": 128,
    "PointMass": 500,
    "Swimmer": 128,
    "Hopper": 512,
    "BipedalWalker": 128,
}
NATIVE = AGENTS["GoalReachAnt"]
TARGETS = 2 * NATIVE
START = "<!-- measured-progress -->"
END = "<!-- end-measured-progress -->"


def machine(rows):
    """Average each resource over the samples where the device was present."""
    if not rows:
        return None
    gpu = [row["gpu"][0] for row in rows if row["gpu"]]
    worker = {}
    for metric in ("cpu", "ram"):
        observed = [r["worker"][metric] for r in rows if r.get("worker", {}).get(metric) is not None]
        worker[metric] = mean(observed) if observed else None
        worker[metric + "_n"] = len(observed)

    def occupancy(samples):
        """Use true capacity to avoid spurious percentage changes from rounding GiB."""
        return mean(100 * used / total for used, total in (r["memory"] for r in samples))

    return {
        "last": rows[-1]["time"],
        "worker": worker,
        "samples": len(rows),
        "gpu_samples": len(gpu),
        "cpu": mean(r["cpu"] for r in rows),
        "ram": occupancy(rows),
        "ram_gib": mean(r["memory"][0] for r in rows),
        "ram_total": rows[-1]["memory"][1],
        "peak_ram": max(r["memory"][0] for r in rows),
        "gpu": mean(g["utilization"] for g in gpu) if gpu else None,
        "vram": occupancy(gpu) if gpu else None,
        "vram_gib": mean(g["memory"][0] for g in gpu) if gpu else None,
        "vram_total": gpu[-1]["memory"][1] if gpu else None,
        "peak_vram": max(g["memory"][0] for g in gpu) if gpu else None,
    }


def process_window(row):
    """Keep short Windows process samples separate from system occupancy."""
    measurements = row["samples"]
    cpu = measurements[-1]["cpu_seconds"] / (row["elapsed"] * row["logical_processors"])
    ram = mean(x["resident"] for x in measurements)
    dedicated = mean(x["dedicated"] for x in measurements)
    invalid = sum(not 0 <= x["active"] <= 100 for x in measurements)
    return {
        "phase": row["phase"],
        "start": row["start"],
        "elapsed": row["elapsed"],
        "samples": len(measurements),
        "invalid_gpu": invalid,
        "gpu": None if invalid else mean(x["active"] for x in measurements),
        "vram": 100 * dedicated / row["video_capacity"],
        "vram_gib": dedicated / 2**30,
        "cpu": 100 * cpu,
        "ram": 100 * ram / row["ram_capacity"],
        "ram_gib": ram / 2**30,
    }


def samples(root):
    """The monitor writes one JSON object per line. Ignore an unfinished trailing record."""
    rows = []
    for path in sorted((root / "resources").glob("*.jsonl")):
        for line in path.read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n") and line.strip():
                rows.append(json.loads(line))
    return sorted(rows, key=lambda row: row["time"])


def writer_stats(root, native_size=NATIVE):
    """Separate complete schemas from adherence to the requested word budget."""
    times = []
    native = controls = stopped = verbose = 0
    for path in sorted((root / "language/write").glob("[0-9][0-9][0-9][0-9].json")):
        target = int(path.stem)
        if target >= 2 * native_size:
            raise ValueError(f"Unknown writer target in {path}")
        response = read(path)
        times.append(response["seconds"])
        if response["finish"] != "stop":
            continue
        stopped += 1
        try:
            answer = json.loads(response["text"])
        except (json.JSONDecodeError, TypeError):
            continue
        fields = ("rule", "exceptions", "prediction")
        if isinstance(answer, dict) and all(
            isinstance(answer.get(k), str) and answer[k].strip() for k in fields
        ):
            native += int(target < native_size)
            controls += int(target >= native_size)
            verbose += int(sum(len(answer[k].split()) for k in fields) > 60)
    recent = mean(times[-30:]) if times else None
    return {
        "count": len(times),
        "stopped": stopped,
        "native_valid": native,
        "control_valid": controls,
        "valid": native + controls,
        "over_budget": verbose,
        "mean_seconds": mean(times) if times else None,
        "recent_seconds": recent,
        "eta_hours": (2 * native_size - len(times)) * recent / 3600 if times else None,
    }


def reader_timing(complete, targets=TARGETS):
    """Total request seconds per finished target, including optional control batches."""
    recent = complete[-32:]
    if not recent:
        return None
    times = [
        read(path)["seconds"] for choices in recent for path in choices.parent.rglob("[0-9][0-9].json")
    ]
    return {
        "targets": len(recent),
        "calls": len(times),
        "seconds_per_panel": sum(times) / len(recent),
        "remaining_hours": (targets - len(complete)) * sum(times) / len(recent) / 3600,
    }


def rollup(root: Path):
    """Only count fully persisted records, even with multiple active processes."""
    from .ars_report import assemble as circuit
    from .car_control import sample as car_control
    from .holds import read_study
    from .point_report import load_point
    from .posture import read_posture
    from .transfer import statuses

    def record(path):
        file = root / path
        return read(file) if file.is_file() else {}

    def count(pattern):
        return sum(1 for _ in root.glob(pattern))

    def trips(name):
        paths = sorted((root / name / "trips").glob("????-actor.json"))
        return {
            "starts": len(paths),
            "hits": sum(read(path)["hit"] for path in paths),
            "planned": COUNT[name],
            "complete": record(f"{name}/summary.json").get("complete", False),
        }

    rows = samples(root)
    groups = {}
    for row in rows:
        phase = row.get("run") or row["status"].get("phase", "startup")
        groups.setdefault(phase, []).append(row)
    qwen = writer_stats(root)
    audits = [read(f) for f in (root / "audit").glob("writer-*.json")]
    complete = sorted(root.glob("language/judge/????/choices.json"))
    calibration = record("language/calibrate/calibration.json").get("summary")
    # The validation follow-up can overlap simulator execution. Never double-count
    # those extra samples when estimating whole-machine use over the main study.
    single = {}
    followup = root.with_name("ant-single")
    if (followup / "audit/change.json").is_file():
        extra = read(followup / "audit/calibration.json")
        changes = read(followup / "audit/change.json")
        if extra["batch"] != 1 or changes["supplement_allowed"] != extra["passed"]:
            raise ValueError("Inconsistent supplemental reader record")
        single = {
            "calibration": extra,
            "change": changes,
            "machine": machine(samples(followup)),
            "process": [process_window(read(f)) for f in (followup / "usage").glob("*.json")],
        }
    return {
        "transfer": statuses(root.parent),
        "ars_circuit": circuit(root.parent / "ars-circuit"),
        "holds": read_study(root.parent / "ant-hold"),
        "posture": read_posture(root.parent / "ant-posture"),
        "car_hold": car_control(root.parent / "car-hold"),
        "point_hold": load_point(root.parent / "point-hold"),
        "single": single,
        "writer": qwen,
        "audit": max(audits, key=lambda a: a["writer_records"], default=None),
        "judged": len(complete),
        "recent_judge": reader_timing(complete),
        "reader_audit": record("audit/calibration.json"),
        "calibration": calibration,
        "trips": {name: trips(name) for name in ("pilot", "discovery", "validation", "test")},
        "machine": machine(rows),
        "process": [process_window(read(f)) for f in sorted((root / "usage").glob("*.json"))],
        "timers": [interval(read(f)) for f in sorted((root / "timers").glob("*.json"))],
        "recent": machine(rows[-6:]),
        "by_phase": {phase: machine(group) for phase, group in groups.items()},
        "rules": record("rules/summary.json").get("rotations", 0),
        "banks": count("rules/errors/*-*.npz"),
        "steering": count("steering/test/start_???.npz"),
        "discovery": count("steering/discovery/start_???.npz"),
        "inventory": sum(len(read(f)["rules"]) for f in (root / "rules").glob("layer-?.json")),
        "secondary": bool(record("secondary/summary.json")),
        "frozen": (root / "freeze.json").exists(),
        "completed": bool(
            record("language/summary.json").get("complete")
            and record("steering/test/summary.json").get("complete")
            and record("rules/summary.json")
            and record("secondary/summary.json")
        ),
    }


def operating_notes(stats):
    """Return plain paragraphs suitable for both Markdown and Typst."""
    q = stats["writer"]
    if q["count"]:
        yield (
            f"Qwen 3.5 produced {q['count']:,} of {TARGETS:,} discovery replies. "
            f"{q['native_valid']:,} native and {q['control_valid']:,} control descriptions had all "
            f"three required fields. Of these, {q['over_budget']:,} exceeded the requested 60 words "
            "by whitespace count. All responses are retained. Format checks do not measure prediction quality. "
            f"Mean request time was {q['mean_seconds']:.2f} seconds, excluding loading and input preparation."
        )
    if audit := stats.get("audit"):
        size = audit["writer_records"]
        if size > q["count"]:
            raise ValueError("Audit extends beyond this snapshot of the writer archive")
        yield (
            f"The input audit reconstructed {size:,} writer prompts from {audit['discovery_frames']:,} "
            f"sampled discovery states. In {audit['bands_overlap']:,} prompts, adjacent activity "
            "bands shared a boundary value. Tied examples can make a proposed response rule ambiguous. "
            f"The audited prefix included {audit['constant']:,} constant targets and {audit['sparse']:,} "
            "targets above their minimum on at most one tenth of the sampled frames. "
            "The original selection and tie handling were retained."
        )
        if check := audit.get("reader_probe"):
            yield (
                f"The longest validation pose repeated across an eight-pair text stress check with the "
                f"longest audited description used {check['eight_pair_stress_prompt']:,} tokenizer IDs. "
                f"The local request budget was {check['context']:,} tokens including up to "
                f"{check['generation_budget']} output tokens. This estimate excludes chat formatting and "
                "uses the separately released tokenizer."
            )
    m = stats["machine"]
    if m:
        details = (
            f"Mean GPU utilization was {m['gpu']:.1f}% and mean video memory use was "
            f"{m['vram']:.1f}%. Peak sampled video memory was {m['peak_vram']:.2f} GiB. "
            if m["gpu_samples"]
            else ""
        )
        yield (
            f"Across {m['samples']:,} samples, mean CPU utilization was {m['cpu']:.1f}% and mean RAM use "
            f"was {m['ram']:.1f}%. Peak sampled RAM was {m['peak_ram']:.2f} GiB. {details}"
            "These readings include other applications and cover only the logged intervals."
        )
    if c := stats["calibration"]:
        verdict = "passed" if c["passed"] else "failed, leaving the language evidence inconclusive"
        acc = c["accuracy"]
        yield (
            f"Local Gemma 4 calibration {verdict}. On {c['pairs']} synthetic pairs, accuracy was "
            f"{acc['exact']:.1%} for the exact rule, {acc['wrong']:.1%} for its reversal and "
            f"{acc['absent']:.1%} without a description. Valid predictions numbered {c['valid_predictions']}."
        )
        if a := stats.get("reader_audit"):
            if a["accuracy"] != acc or c["passed"] != a["passed"]:
                raise ValueError("The reader audit and calibration outcomes diverge")
            lo, hi = a["prompt_range"]
            side = a["a_fraction"]
            yield (
                f"The reader audit checked {a['requests']} raw calibration requests. The server "
                f"reported {lo:,} to {hi:,} prompt tokens. Gemma chose A on {side['exact']:.1%} "
                f"of exact, {side['wrong']:.1%} of reversed and {side['absent']:.1%} of undescribed "
                "comparisons. Always choosing A would also score 50% on this balanced calibration. "
                "The validity gates were kept as specified."
            )
            yield (
                f"Keeping the example order fixed and reversing the exact rule left "
                f"{a['reversed_equal']} of {c['pairs']} answers unchanged. Without a description, "
                f"the {a['batches_per_condition']} batches yielded {a['absent_patterns']} distinct "
                f"answer sequence(s). In {a['absent_alternating']} batches the answers alternated "
                "at every position. This pattern check was added after observing calibration."
            )
    if single := stats.get("single"):
        a = single["calibration"]
        change = single["change"]
        signs = change["reversal_changes"]
        result = "passed" if a["passed"] else "failed"
        yield (
            f"In a separate exploratory check, the same reader received one pair per request. "
            f"Exact accuracy was {a['accuracy']['exact']:.1%} "
            f"({100 * change['exact_change']:+.1f} percentage points relative to batching), "
            f"reversed accuracy was {a['accuracy']['wrong']:.1%} and accuracy without a rule was "
            f"{a['accuracy']['absent']:.2%}. Reversing the rule changed {signs['single']} "
            f"answers versus {signs['original']} with batching. The single-pair reader {result} "
            "the same thresholds. This diagnostic leaves the original language result inconclusive."
        )
        side = a["a_fraction"]
        yield (
            f"With one pair, Gemma chose A on {side['exact']:.1%} of exact, {side['wrong']:.1%} "
            f"of reversed and {side['absent']:.1%} of undescribed pairs. Invalid positions numbered "
            f"{change['invalid_positions']['single']} in this diagnostic. The same poses were used. "
            "Prompt length, answer length and the position of each comparison changed together."
        )


def progress_table(stats):
    """Use separate denominators for study coverage and completed evaluations."""
    q = stats["writer"]
    transfer = stats.get("transfer", [])
    total = sum(AGENTS.values())
    n = stats["inventory"] + sum(x["inventory"] for x in transfer)
    completed = int(stats["completed"]) + sum(x["completed"] for x in transfer)
    written = q["count"] + sum(x["writer"]["count"] for x in transfer)
    parts = [
        "## Study coverage",
        (
            f"Rules cover {n:,} of the {total:,} planned neurons ({n / total:.1%}). "
            f"{completed} of {len(AGENTS)} policies have completed the neuron comparisons. "
            "These counts describe coverage. They do not measure elapsed or remaining compute."
        ),
    ]
    if stats.get("holds"):
        from .holds import progress as hold_progress

        parts.extend(hold_progress(stats["holds"]))
    if posture := stats.get("posture"):
        from .posture import progress as posture_progress

        parts.extend(posture_progress(posture))
    if point := stats.get("point_hold"):
        from .posture import resource_table

        parts.append("### PointMass direction tests")
        phases = [k for k in ("pilot", "screen", "replicate") if k in point]
        parts.append(
            "Verified stages include "
            + ", ".join(phases)
            + ". See [results](experiments/point-hold/experiment.md) and [design](point-hold-protocol.md)."
        )
        parts.append(resource_table(point["machine"]))
    if car := stats.get("car_hold"):
        from .car_control import progress as car_progress

        parts.append("### Sustained MountainCar follow-up")
        parts.append(
            "[Supplementary results](experiments/car-hold/experiment.md) · " + car_progress(car)
        )
    circuit = stats.get("ars_circuit")
    if circuit:
        from .ars_report import brief
        from .posture import resource_table

        parts.append("### One-layer MountainCar circuit")
        parts.append(brief(circuit) + " [Methods and estimates](experiments/ars-circuit/experiment.md)")
        parts.append(resource_table(circuit["machine"]))
        parts.append(
            "The CPU simulation columns cover the worker processes. The other columns describe "
            "the whole computer. Fitting includes the stopped replay attempt. No GPU was used by this test."
        )
    if transfer:
        from .records import remaining
        from .transfer import progress

        stages = completed + (2 if circuit and "circuit" in circuit else 0)
        next_stage = (
            "The deeper MountainCar circuit is next."
            if circuit and "circuit" in circuit
            else "The first circuit awaits its reserved assessment."
            if circuit
            else "Circuit runs have yet to start."
        )
        parts.append(
            f"The [plan](plan.md) has three stages for each controller, covering individual "
            f"neurons, circuit analysis and reconstruction. Counting these equally gives "
            f"{stages} of {3 * len(AGENTS)} completed controller stages "
            f"({stages / (3 * len(AGENTS)):.1%}). {next_stage} "
            "This coarse count assigns no partial credit to work underway."
        )
        work = remaining(stats, total)
        if work["seconds"]:
            parts.append(
                f"The remaining {work['writer']:,} Qwen targets and {work['reader']:,} Gemma "
                f"panels would use about {work['seconds'] / 3600:.2f} hours of local inference "
                f"at the latest sampled rates ({work['write']:.2f} and {work['judge']:.2f} "
                "seconds per target). Prompt sizes differ by controller. Calibration, startup, "
                "simulation, estimates, reviews and publication take additional time. No fixed "
                "waiting period is scheduled between stages."
            )
        parts.extend(progress(transfer))
    parts.append("## Ant snapshot from the archived records")
    parts.append("| Phase | Complete | Planned | What it measures |\n| --- | ---: | ---: | --- |")
    table = []
    for name, row in stats["trips"].items():
        detail = f"{row['hits']} goals reached in saved original trials" if row["starts"] else "Pending"
        table.append((name.capitalize() + " starts", row["starts"], row["planned"], detail))
    table.extend(
        [
            ("Paired discovery", stats["discovery"], 32, "Choose candidates from alternate goals"),
            (
                "Qwen discovery replies",
                q["count"],
                TARGETS,
                "Native responses and first rotation, including constants",
            ),
            (
                "Gemma calibration",
                int(bool(stats["calibration"])),
                1,
                "Synthetic comparisons on validation poses",
            ),
            ("Held-out rule comparison", stats["banks"], 128, "Rotation fits across layers"),
            (
                "Blinded Gemma panels",
                stats["judged"],
                TARGETS,
                "One panel per target, including failures",
            ),
            (
                "Paired steering test",
                stats["steering"],
                128,
                "Both directions per reset, with matched controls",
            ),
            (
                "Sensitivity analysis",
                int(stats["secondary"]),
                1,
                "Alternative rules, inputs and random features",
            ),
        ]
    )
    parts[-1] += "".join(
        f"\n| {name} | {done:,} | {planned:,} | {why} |" for name, done, planned, why in table
    )
    if q["count"]:
        parts.append(
            f"{q['count'] / TARGETS:.1%} of Ant writer requests and "
            f"{written / (2 * total):.1%} of projected study writer requests are archived."
        )
        if q["count"] < TARGETS:
            parts.append(
                f"At the snapshot, the last {min(30, q['count'])} Qwen calls averaged "
                f"{q['recent_seconds']:.2f} seconds. The remaining {TARGETS - q['count']:,} calls "
                f"would take about {q['eta_hours']:.2f} hours at that rate, excluding interruptions."
            )
    timing = stats.get("recent_judge")
    if stats["judged"] < TARGETS and timing:
        parts.append(
            f"The last {timing['targets']} complete Gemma targets took {timing['calls']} "
            f"requests, averaging {timing['seconds_per_panel']:.2f} seconds per target. "
            f"The remaining {TARGETS - stats['judged']:,} targets would need about "
            f"{timing['remaining_hours']:.2f} hours at this rate. Extra sparse and reversed "
            "controls vary by target. This estimate excludes interruptions."
        )
    elif not timing and (audit := stats.get("reader_audit")):
        parts.append(
            f"Median Gemma calibration time was {audit['seconds_median']:.2f} seconds per request. "
            f"At that rate the {audit['nominal_requests']:,} standard reader batches alone would "
            f"need {audit['nominal_hours']:.2f} hours. This excludes extra controls, loading and "
            "interruptions. Calibration prompts differ from the actual descriptions."
        )
    if m := stats["machine"]:
        parts.append(
            f"Latest resource sample at {m['last']}. Values below are sample means for the "
            "whole computer, including unrelated applications. Missing GPU samples are excluded."
        )
        parts.append(
            "| Phase | Samples | CPU | RAM | GPU | VRAM |\n| --- | ---: | ---: | ---: | ---: | ---: |"
        )
        for group, row in [*stats["by_phase"].items(), ("Most recent samples", stats["recent"])]:
            measures = [
                f"{row[k]:.1f}%" if row[k] is not None else "unknown"
                for k in ("cpu", "ram", "gpu", "vram")
            ]
            parts[-1] += f"\n| {group} | {row['samples']} | " + " | ".join(measures) + " |"
    if windows := stats.get("process"):
        parts.append(
            "The following [short Windows measurements](../results/ant-sb3/usage/) isolate local "
            "inference. GPU shows the runner's busiest engine. VRAM is the runner's dedicated "
            "allocation. CPU and RAM include the model runner, local serving process and study "
            "worker. CPU uses total logical capacity. The sum of working sets can count shared "
            "pages more than once. These samples do not cover the full run."
        )
        parts.append(
            "| Phase | Start UTC | Seconds | CPU | RAM | GPU | VRAM |\n"
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
        )
        for sample in sorted(windows, key=lambda x: x["start"]):
            util = f"{sample['gpu']:.1f}%" if sample["gpu"] is not None else "unavailable"
            parts[-1] += (
                f"\n| {sample['phase']} | {sample['start'][:19]} | {sample['elapsed']:.1f} "
                f"| {sample['cpu']:.1f}% | {sample['ram']:.1f}% ({sample['ram_gib']:.2f} GiB) "
                f"| {util} | {sample['vram']:.1f}% ({sample['vram_gib']:.2f} GiB) |"
            )
        for sample in windows:
            if sample["invalid_gpu"]:
                parts.append(
                    f"The {sample['phase']} process GPU counter gave {sample['invalid_gpu']} "
                    f"out-of-range readings among {sample['samples']} samples. We withheld the "
                    "entire process utilization estimate for that interval. Raw values are retained. "
                    "VRAM, CPU, RAM and whole-machine readings use separate counters."
                )
    for timer in stats.get("timers", []):
        result = (
            f"The Gemma process's busiest engine averaged {timer['gpu']:.1f}% over the interval."
            if timer["gpu"] is not None
            else f"GPU utilization is unavailable. Invalid engine counters numbered {timer['invalid']}."
        )
        if "vram" in timer:
            result += (
                f" The same interval began at {timer['start']} and averaged "
                f"{timer['vram']:.1f}% dedicated video memory ({timer['vram_gib']:.2f} GiB)."
            )
        parts.append(
            f"A separate [Windows counter sample](../results/ant-sb3/timers/) lasted "
            f"{timer['elapsed']:.1f} seconds. {result} This uses the cumulative running times at both ends, "
            "a different statistic from averaging one-second maxima. CPU uses total capacity. "
            "RAM is the working set at the end of the interval."
        )
        parts.append(
            "| Concurrent work | CPU | RAM |\n| --- | ---: | ---: |\n"
            + "\n".join(
                f"| {phase} | {w['cpu']:.2f}% | {w['ram']:.2f}% |"
                for phase, w in sorted(timer["work"].items())
            )
        )
    if single := stats.get("single"):
        parts.append(
            "The [single-pair diagnostic](experiments/ant/reader-diagnostic.md) is exploratory. "
            "The following rows compare exact-rule accuracy on identical validation pairs."
        )
        groups = single["change"]["groups"]
        parts.append(
            "| Signed field | Rule | Batched | Single | Difference (pp) |\n"
            "| --- | --- | ---: | ---: | ---: |\n"
            + "\n".join(
                f"| {g['field']} | {g['higher_for']} | {g['original']:.2%} | "
                f"{g['single']:.2%} | {100 * g['exact_change']:+.2f} |"
                for g in groups
            )
        )
        if m := single.get("machine"):
            gpu_note = (
                f"{m['gpu']:.1f}% GPU and {m['vram']:.1f}% VRAM"
                if m["gpu_samples"]
                else "no available GPU measurements"
            )
            parts.append(
                f"The [one-pair run](../results/ant-single/) overlapped other work. Its {m['samples']} "
                f"machine samples averaged {m['cpu']:.1f}% CPU, {m['ram']:.1f}% RAM, and {gpu_note}."
            )
        for w in single["process"]:
            gpu = f"{w['gpu']:.1f}% GPU" if w["gpu"] is not None else "unavailable GPU utilization"
            parts.append(
                f"The diagnostic process sample covered {w['elapsed']:.1f} seconds with "
                f"{w['cpu']:.1f}% CPU, {w['ram']:.1f}% RAM, {gpu} and {w['vram']:.1f}% VRAM."
            )
    parts.extend(operating_notes(stats))
    parts.append(
        "All checkpoints are pretrained. No hosted inference or GPU rental charges were incurred. "
        "Electricity is unmetered. The [run matrix](runs.md) lists the remaining models and circuits. "
        "See the [local monitor](http://127.0.0.1:18436/) for live progress."
    )
    return "\n\n".join(parts)


def update_history(path: Path, text: str):
    """Replace only the delimited live section while preserving earlier milestones."""
    if not path.is_file():
        return
    history = path.read_text(encoding="utf-8")
    if history.count(START) != history.count(END) or history.count(START) > 1:
        raise ValueError("Ambiguous progress history delimiters")
    if START in history:
        before, tail = history.split(START)
        after = tail.split(END)[1]
    else:
        title, _, rest = history.partition("\n\n")
        before, after = title + "\n\n", "\n\n" + rest
    path.write_text(f"{before}{START}\n{text}\n{END}{after}", encoding="utf-8", newline="\n")
