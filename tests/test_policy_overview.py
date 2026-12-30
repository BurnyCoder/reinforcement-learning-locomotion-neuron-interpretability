"""Controller comparison should distinguish absolute skill from the basis contrast."""

from pathlib import Path

import pytest

from locomotion.runtime import read
from publication.compare_plot import LABELS, overview
from publication.heldout import Results


def test_incomplete_ledger_cannot_imply_an_overall_result():
    result = Results()
    overview(result, {"ledger": {"completed": False, "transfer": []}})
    assert not result.md


def test_verified_results_use_original_linear_trees_and_calibration_arms():
    data = read(Path("docs/data.json"))
    if not data["ledger"]["transfer"][-1]["completed"]:
        pytest.skip("Last controller still under evaluation")
    r = Results()
    overview(r, data)
    cells = next(block for block in r.md if block.startswith("| Controller"))
    rows = cells.splitlines()[2:]
    assert len(rows) == len(LABELS)
    for i, line in enumerate(rows):
        if i == 0:
            rule = data["rules"]
            linear = data["secondary"]["comparisons"]["linear"]
            check = read("results/ant-sb3/language/calibrate/calibration.json")
        else:
            key = data["transfer"][i - 1]["key"]
            folder = Path("results/transfer") / key
            raw = read(folder / "score/summary.json")
            rule, linear = raw["primary"], raw["secondary"]["linear"]
            check = read(folder / "language/calibrate/calibration.json")
        entries = [v.strip() for v in line.strip("|").split("|")]
        assert entries[1:4] == [f"{v:.4f}" for v in [rule["native"], rule["rotated"], linear["native"]]]
        assert entries[4:] == [
            f"{check['summary']['accuracy'][k]:.1%}" for k in ("exact", "wrong", "absent")
        ]
    data["transfer"][-1]["key"] = "car-ars"
    with pytest.raises(ValueError):
        overview(Results(), data)
