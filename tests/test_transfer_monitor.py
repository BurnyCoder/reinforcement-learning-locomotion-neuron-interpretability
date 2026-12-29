"""Check progress and phase resource estimates without reading any hidden outcomes."""

import pytest

from locomotion.runtime import save_json
from publication.monitor import live, process_group


def test_resume_status_and_partial_counts(tmp_path):
    base = tmp_path / "results"
    assert live(base) == {}
    folder = base / "transfer/car-ars"
    save_json(folder / "status.json", {"phase": "discovery", "completed": 2, "total": 256})
    for i in [0, 1]:
        (folder / f"discovery/actor/{i:04d}.npz").parent.mkdir(exist_ok=True, parents=True)
        (folder / f"discovery/actor/{i:04d}.npz").touch()
    save_json(folder / "language/write/0000.json", {"incomplete": "reply"})
    current = live(base)
    assert current["status"]["split"] == "MountainCar ARS"
    assert current["status"]["done"] == 2
    data = {s["key"]: s for s in current["counts"]}
    assert data["write"]["planned"] == 32 and data["write"]["done"] == 1
    assert data["discovery"]["done"] == 2 and data["discovery"]["planned"] == 256
    assert data["basis"]["planned"] == 33
    assert "accuracy" not in current
    save_json(folder / "status.json", {"phase": "judge", "done": 29, "planned": 32})
    assert live(base)["status"]["done"] == 29


def test_process_estimates_keep_single_measurement_and_child_churn():
    a = {(1, 0.0): (1.0, 500), (2, 1.0): (0.2, 250)}
    b = {(1, 0.0): (3.0, 450), (2, 1.0): (1.2, 150)}
    row = process_group(a, b, 3, 4, 1000)
    assert row["cpu"] == pytest.approx(25) and row["ram"] == 60
    assert process_group({}, a, 0, 4, 1000)["cpu"] is None
    assert process_group(a, {(1, 1.0): (3.0, 450)}, 4, 4, 1000)["cpu"] is None


def test_posture_progress_survives_a_simultaneous_local_model(tmp_path):
    base = tmp_path / "results"
    save_json(base / "ant-posture/status.json", {"phase": "screen", "done": 1, "planned": 256})
    save_json(base / "transfer/pointmass/status.json", {"phase": "write", "done": 10, "planned": 1000})
    save_json(base / "point-hold/status.json", {"phase": "pilot", "completed": 2, "total": 2})
    r = live(base)
    assert r["status"]["phase"] == "write"
    counts = {row["key"]: row for row in r["counts"]}
    assert counts["ant-posture"]["planned"] == 256
    assert counts["point-hold"]["done"] == 2
    assert "accuracy" not in r
