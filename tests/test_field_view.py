"""Check that the explorer shows exactly the frozen names, signs and scores."""

import numpy as np
import pytest

from locomotion.runtime import read
from publication.field_report import load_fields


def test_explorer_retains_each_basis_and_all_empty_or_multiple_lists():
    from pathlib import Path

    root = Path("results/rule-fields")
    studies = load_fields(root)
    assert studies
    for study in studies:
        folder = root / study["key"]
        plan = read(folder / "freeze.json")
        raw = read(folder / "summary.json")
        assert study["widths"] == plan["widths"]
        assert study["names"] == plan["names"]
        n = 2 * sum(plan["widths"])
        assert len(study["fields"]) == len(study["rules"]) == n
        for i in range(n):
            assert study["fields"][i] == [[k, plan["signs"][i][k]] for k in plan["selected"][i]]
        for k in ("assigned", "uniform", "shuffled"):
            np.testing.assert_array_equal(study["scores"][k], raw["per_target"][k])


def test_explorer_refuses_a_mixed_writer(tmp_path):
    import shutil
    from pathlib import Path

    from locomotion.runtime import save_json

    src = Path("results/rule-fields/car-ars")
    dest = tmp_path / "rule-fields/car-ars"
    dest.mkdir(parents=True)
    for name in ("summary.json", "freeze.json"):
        shutil.copyfile(src / name, dest / name)
    save_json(tmp_path / "transfer/car-ars/language/frozen.json", {"entries": []})
    with pytest.raises(ValueError, match="writer"):
        load_fields(dest.parent)
