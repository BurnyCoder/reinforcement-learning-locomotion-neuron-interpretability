"""Check the operating report with synthetic records, independently of any policy."""

import json

import pytest

from locomotion.runtime import save_json
from publication.ledger import machine, rollup, writer_stats


def test_supplement_never_replaces_primary_reader(tmp_path):
    root = tmp_path / "ant-sb3"
    followup = tmp_path / "ant-single"
    save_json(root / "language/calibrate/calibration.json", {"summary": {"passed": False}})
    save_json(followup / "audit/calibration.json", {"passed": True, "batch": 1})
    assert not rollup(root)["single"]
    save_json(followup / "audit/change.json", {"supplement_allowed": True})
    result = rollup(root)
    assert result["single"]["calibration"]["passed"]
    assert not result["calibration"]["passed"]


def test_samples_use_real_capacity_and_keep_unknowns():
    """Never infer idle GPU use from a missing device."""
    cpu = {"time": "2026-01-02T03:04:05Z", "cpu": 10, "memory": [15, 20], "gpu": []}
    gpu = {"utilization": 60, "memory": [3, 8]}
    rows = [cpu, {**cpu, "cpu": 20, "gpu": [gpu]}]
    observed = machine(rows)
    assert observed["samples"] == 2 and observed["gpu_samples"] == 1
    assert (observed["cpu"], observed["ram"], observed["gpu"], observed["vram"]) == (15, 75, 60, 37.5)
    assert machine([cpu])["gpu"] is None
    assert machine([]) is None


def test_writer_coverage_includes_failures_and_excludes_pilot(tmp_path):
    """Correct JSON and useful prediction are separate claims."""
    reply = {
        "seconds": 2.5,
        "finish": "stop",
        "text": json.dumps({"rule": "r", "prediction": "p", "exceptions": "e"}),
    }
    for path in ["pilot/0000", "write/0000", "write/1024"]:
        save_json(tmp_path / "language" / f"{path}.json", reply)
    save_json(tmp_path / "language/write/0001.json", {**reply, "finish": "length"})
    record = writer_stats(tmp_path)
    assert record["count"] == 3 and record["valid"] == 2
    assert record["native_valid"] == 1 and record["control_valid"] == 1
    assert record["eta_hours"] == pytest.approx((2048 - 3) * 2.5 / 3600)
    assert rollup(tmp_path)["judged"] == 0


def test_ledger_keeps_last_lines_after_repeated_render(tmp_path):
    """The machine-generated segment never overwrites the research history."""
    from publication.ledger import update_history

    file = tmp_path / "progress.md"
    file.write_text("# Progress\n\nFirst milestone.\n", encoding="utf-8")
    update_history(file, "partial")
    update_history(file, "complete")
    text = file.read_text(encoding="utf-8")
    assert "partial" not in text and text.count("complete") == 1
    assert text.endswith("First milestone.\n")
    assert file.read_bytes().count(b"\r") == 0


def test_reader_eta_counts_only_complete_panel_folders_and_keeps_extra_calls(tmp_path):
    """Include the optional controls in measured time. Ignore an unfinished target."""
    root = tmp_path / "language/judge"
    for name in ("0000/00", "0000/08", "0000/wrong/00", "0001/00", "0001/sparse/00", "0002/00"):
        save_json(root / (name + ".json"), {"seconds": 2})
    for name in ("0000", "0001"):
        save_json(root / name / "choices.json", {"target": int(name)})
    result = rollup(tmp_path)
    assert result["judged"] == 2
    assert result["recent_judge"]["seconds_per_panel"] == 5
    assert result["recent_judge"]["calls"] == 5
    assert result["recent_judge"]["remaining_hours"] == pytest.approx((2048 - 2) * 5 / 3600)


def test_process_windows_are_distinct_from_system_totals(tmp_path):
    """CPU time already accumulates, while engine and memory are gauges."""
    data = {
        "phase": "write",
        "start": "2026-12-29T15:00:00Z",
        "elapsed": 10.0,
        "ram_capacity": 1000,
        "video_capacity": 400,
        "logical_processors": 4,
        "samples": [
            {"active": 60, "cpu_seconds": 2, "dedicated": 200, "resident": 60},
            {"active": 90, "cpu_seconds": 4, "dedicated": 100, "resident": 100},
        ],
    }
    save_json(tmp_path / "usage/write-interval.json", data)
    stats = rollup(tmp_path)
    assert stats["machine"] is None
    usage = stats["process"][0]
    assert usage["cpu"] == 10 and usage["ram"] == 8
    assert usage["gpu"] == 75 and usage["vram"] == 37.5
    data["samples"][0]["active"] = 105
    save_json(tmp_path / "usage/write-interval.json", data)
    stats = rollup(tmp_path)
    assert stats["process"][0]["gpu"] is None
    assert stats["process"][0]["invalid_gpu"] == 1
    assert stats["process"][0]["vram"] == 37.5
