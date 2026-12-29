"""The local dashboard counts completed outputs without reading held-out answers."""

from locomotion.dashboard import phase_counts


def test_parallel_phases_do_not_override_one_another_or_count_temporary_files(tmp_path):
    for name in (
        "language/write/0000.json",
        "language/write/model.json",
        "language/calibrate/0/absent/00.json",
        "test/trips/0000-actor.json",
        "test/trips/0000-zero.json",
        "test/trips/0000.npz",
        "rules/errors/1-12.npz",
        "rules/errors/1-13.npz.tmp",
        "language/judge/0000/choices.json",
        "language/judge/0001/00.json",
        "steering/test/start_000.npz",
        "secondary/basis-0-0.npz",
    ):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("unreadable outcomes")
    counts = {row["key"]: row for row in phase_counts(tmp_path)}
    assert counts["write"]["done"] == 1
    assert counts["calibrate"]["done"] == 1
    assert counts["test"]["done"] == 2
    assert counts["judge"]["done"] == 1
    assert counts["rotations"]["done"] == counts["steering"]["done"] == counts["secondary"]["done"] == 1
    assert counts["judge"]["planned"] == 2048
    assert counts["test"]["planned"] == 4 * 256
    assert counts["rotations"]["planned"] == 4 * 32
    assert counts["secondary"]["planned"] == 4 * 5


def test_empty_disk_keeps_expected_counts(tmp_path):
    rows = phase_counts(tmp_path)
    assert len(rows) == 7
    assert all(r["done"] == 0 and r["planned"] > 0 for r in rows)
