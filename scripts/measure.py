"""Run one stage in the foreground with whole-machine resource sampling.

Example: uv run --frozen python scripts/measure.py llm-calibrate
The child streams its complete terminal output as usual. The monitor only saves
aggregate CPU, RAM, GPU utilization, VRAM and task progress, never terminal text.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.dashboard import resources
from locomotion.runtime import ROOT, START
from publication.monitor import WorkerMeter
from publication.status_read import latest


def measure(stage, arguments, period=10):
    """Stop recording when this process finishes, including partial runs and errors."""
    # Keep the optional format diagnostic independent of the preregistered reader.
    if stage == "single-calibrate":
        from supplement.single import SINGLE

        root, entry = SINGLE, ["scripts/single_reader.py"]
    elif stage == "holds":
        from sustained.design import ROOT as HOLD_ROOT

        root, entry = HOLD_ROOT, ["-I", "scripts/ant_holds.py"]
        stage, period = arguments[0], 5
    elif stage == "posture":
        root, entry = Path("results/ant-posture"), ["-I", "scripts/ant_posture.py"]
        stage, period = arguments[0], 4
    elif stage == "hopper-hold":
        root, entry = Path("results/hopper-hold"), ["-I", "scripts/hopper_hold.py"]
        stage, period = arguments[0], 3
    elif stage == "foot-goal":
        root, entry = Path("results/foot-goal"), ["-I", "scripts/foot_goal.py"]
        stage, period = arguments[0], 2
    elif stage == "ars-circuit":
        root, entry = Path("results/ars-circuit"), ["-I", "scripts/ars_circuit.py"]
        stage, period = arguments[0], 3
    elif stage == "car-hold":
        root, entry = Path("results/car-hold"), ["-I", "scripts/car_hold.py"]
        stage, period = arguments[0], 2
    elif stage == "point-hold":
        root, entry = Path("results/point-hold"), ["-I", "scripts/point_holds.py"]
        stage, period = arguments[0], 2
    elif stage == "transfer":
        from transfer.actor import KEYS

        if len(arguments) < 2 or arguments[0] not in KEYS:
            raise ValueError("Expected a transfer controller and stage")
        root = Path("results/transfer") / arguments[0]
        runner = "windows_transfer.py" if sys.platform == "win32" else "transfer.py"
        if arguments[0] == "pointmass":
            runner = "pointmass_transfer.py"
        stage, entry = arguments[1], ["-I", "scripts/" + runner]
        if stage in ("pilot", "controls", "discovery", "validation", "test", "fit", "freeze"):
            period = 2
    else:
        root, entry = ROOT, ["run.py", stage]
    folder = root / "resources"
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-X", "utf8", *entry, *arguments]
    with (
        (folder / f"{START}.jsonl").open("x", encoding="utf-8", newline="\n") as out,
        subprocess.Popen(command) as child,
    ):
        worker = WorkerMeter(child.pid)
        while child.poll() is None:
            row = resources()
            row["worker"] = worker.sample()
            row.update(time=datetime.now(UTC).isoformat(), run=stage)
            # Several independent workers may share the dashboard's last update.
            # Run identifies the measured interval, status is context only.
            try:
                row["status"] = latest(root / "status.json")
            except (ValueError, OSError):
                row["status"] = {}
            print(json.dumps(row), file=out, flush=True)
            try:
                child.wait(timeout=period)
            except subprocess.TimeoutExpired:
                continue
        return child.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    raise SystemExit(measure(args.stage, args.arguments))
