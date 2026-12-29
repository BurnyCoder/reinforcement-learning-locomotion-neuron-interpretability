"""Check report regeneration against small fixtures without running any models."""

import pytest

from publication.records import insert, remaining, matrix


def test_marked_insert_preserves_human_notes(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("# Notes\n\nKeep this.\n\n## Later\nMore.\n")
    insert(path, "old", "## Later")
    insert(path, "new", "## Later")
    expected = path.read_text()
    assert expected.index("Keep this.") < expected.index("new") < expected.index("More.")
    assert "old" not in expected
    insert(path, "new", "## Later")
    assert path.read_text() == expected
    path.write_text(expected.replace("<!-- end-run-record -->", ""))
    with pytest.raises(ValueError):
        insert(path, "don't clobber")


def mock():
    stats = {
        "inventory": 3,
        "writer": {"count": 6, "recent_seconds": 2.0},
        "judged": 6,
        "recent_judge": {"seconds_per_panel": 3.0},
        "completed": True,
        "transfer": [
            {
                "n": 2,
                "name": "Car",
                "key": "car-ars",
                "phase": "Writing",
                "inventory": 2,
                "completed": False,
                "writer": {"count": 1},
                "judged": 0,
                "trials": {},
                "calibration": None,
                "timing": None,
            }
        ],
    }
    return {
        "ledger": stats,
        "transfer": [{"key": "car-ars"}],
        "rules": {"delta": 0.0, "ci": [-1.0, 1.0]},
        "language": {"native": {"gain": 0.0}, "calibration": {"passed": False}},
    }


def test_estimates_are_explicit_and_keep_zero():
    data = mock()
    total = remaining(data["ledger"], total=5)
    assert total["seconds"] == 2 * 3 + 3 * 4
    assert total["writer"] == 3 and total["reader"] == 4
    html = matrix(data, "reports/experiments/")
    assert "+0.0000" in html and "inconclusive" in html
    assert "Writing" in html and "—" in html
    assert "car-ars/experiment.md" not in html


def test_reports_do_not_silently_change_policy():
    data = mock()
    data["transfer"][0]["key"] = "different"
    with pytest.raises(ValueError):
        matrix(data, "reports/experiments/")
