"""Check the operating report with synthetic records, independently of any policy."""

import json

import pytest

from locomotion.runtime import save_json
from publication.ledger import machine, rollup, writer_stats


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
