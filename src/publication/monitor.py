"""Local-only phase coverage and worker process sampling for later policies."""

from time import monotonic

import psutil

from locomotion.runtime import COUNT, read

from .ledger import AGENTS
from .status_read import latest as read_progress
from .transfer import NAMES


def live(results):
    """Keep simultaneous physical trials visible alongside the active language records."""
    data = primary(results)
    for key, name in (("ant-posture", "Ant posture"), ("point-hold", "PointMass hold")):
        path = results / key / "status.json"
        if not path.is_file():
            continue
        rec = read_progress(path)
        done = rec.get("completed", rec.get("done"))
        total = rec.get("total", rec.get("planned"))
        phase = rec["phase"]
        if done is None or total is None:
            continue
        data.setdefault("counts", []).append(
            {
                "key": key,
                "label": f"{name} · {phase}",
                "planned": total,
                "done": done,
            }
        )
        if "status" not in data:
            data["status"] = {"phase": phase, "split": name, "done": done, "planned": total}
    return data


def primary(results):
    """Choose the most recently updated policy. Only count atomic records during a test."""
    sources = [results / "transfer" / key / "status.json" for key in NAMES]
    sources.append(results / "ant-hold/status.json")
    recent = max((p for p in sources if p.is_file()), key=lambda p: p.stat().st_mtime_ns, default=None)
    if recent is None:
        return {}
    root = recent.parent
    if root.name == "ant-hold":
        from sustained.design import COUNTS, UNITS
        from sustained.experiment import BLOCK

        counts = []
        for key in ("pilot", "screen", "replicate", "bearings"):
            total = COUNTS[key] * (UNITS // BLOCK if key == "screen" else 1)
            label = {
                "pilot": "Identity checks",
                "screen": "Single-unit screen blocks",
                "replicate": "New paired starts",
                "bearings": "Full-circle starts",
            }[key]
            glob = "???_????.npz" if key == "screen" else "???.npz"
            counts.append(
                {
                    "key": key,
                    "label": label,
                    "done": len(list((root / key).glob(glob))),
                    "planned": total,
                }
            )
        return {
            "counts": counts,
            "status": read_progress(recent),
            "metrics": ["Sustained Ant interventions · separate from the original goal swap"],
        }
    name = NAMES[root.name]
    n = 2 * AGENTS[name]
    layers = 1 if root.name == "car-ars" else 2
    latest = read_progress(recent)
    status = {
        "split": name,
        "phase": latest["phase"],
        "arm": latest.get("arm"),
        "done": latest.get("done", latest.get("completed")),
        "planned": latest.get("planned", latest.get("total")),
    }
    plans = [
        ("pilot", "Original pilot", "pilot/actor/????.npz", COUNT["pilot"]),
        ("controls", "Zero and random controls", "controls/*/????.npz", 2 * COUNT["pilot"]),
        ("discovery", "Discovery trips", "discovery/actor/????.npz", COUNT["discovery"]),
        ("validation", "Validation trips", "validation/actor/????.npz", COUNT["validation"]),
        ("rules", "Native rule layers", "rules/layer-?.json", layers),
        ("select", "Candidate search", "edits/discovery/start_???.npz", 32),
        ("write", "Qwen descriptions", "language/write/????.json", n),
        ("calibrate", "Gemma calibration calls", "language/calibrate/?/*/??.json", 48),
        ("test", "Test trips", "test/actor/????.npz", COUNT["test"]),
        ("basis", "Rule comparisons", "score/basis-?-*.npz", 33 * layers),
        ("judge", "Gemma panels", "language/judge/????/choices.json", n),
        ("steering", "Intervention starts", "edits/test/start_???.npz", 128),
    ]
    counts = [
        {"key": k, "label": label, "done": sum(1 for _ in root.glob(glob)), "planned": total}
        for k, label, glob, total in plans
    ]
    result = {"counts": counts, "status": status}
    # Display only finished evaluation summaries. Never expose a running held-out score.
    metrics = []
    for phase in ("pilot", "controls", "test"):
        path = root / phase / "summary.json"
        if path.is_file() and (rec := read(path)).get("complete"):
            for arm, values in rec["summary"].items():
                if phase == "controls" and arm == "actor":
                    continue
                outcome = (
                    f"mean speed {values['speed']['mean']:.3f}"
                    if root.name in ("hopper", "swimmer")
                    else f"{values['arrived']}/{values['starts']} arrivals"
                )
                metrics.append(
                    f"{phase} {arm} · {outcome} · mean return {values['return']['mean']:.2f}"
                )
    result["metrics"] = metrics
    return result


def process_group(previous, current, elapsed, logical, total):
    """Only estimate utilization when exactly the same processes span both samples."""
    stable = current and previous.keys() == current.keys() and elapsed > 0
    seconds = sum(value[0] - previous[k][0] for k, value in current.items()) if stable else None
    ram = sum(value[1] for value in current.values())
    cpu = 100 * seconds / (elapsed * logical) if seconds is not None and seconds >= 0 else None
    return {"cpu": cpu, "ram": 100 * ram / total if current else None, "workers": len(current)}


class WorkerMeter:
    """Track only the launched process and descendants, excluding any independent model server.

    https://psutil.readthedocs.io/en/latest/#psutil.Process.children
    """

    def __init__(self, pid):
        self.parent = psutil.Process(pid)
        self.total = psutil.virtual_memory().total
        self.logical = psutil.cpu_count()
        self.previous = {}
        self.when = monotonic()

    def sample(self):
        try:
            current = {}
            for p in [self.parent, *self.parent.children(recursive=True)]:
                with p.oneshot():
                    times = p.cpu_times()
                    current[(p.pid, p.create_time())] = (times.user + times.system, p.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            current = {}
        now = monotonic()
        result = process_group(self.previous, current, now - self.when, self.logical, self.total)
        self.previous, self.when = current, now
        return result
