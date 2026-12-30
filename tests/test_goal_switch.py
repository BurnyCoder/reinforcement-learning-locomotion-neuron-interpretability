"""Cross-check the export and the paper against every fresh body, including both histories."""

import json
from pathlib import Path
import numpy as np
import pytest
from publication.goal_switch import paired, cell_deltas


def test_reversal_signs_do_not_depend_on_control_origin():
    data = {"cells": {k: {"tips": np.zeros((2, 2, 4))} for k in ("original", "full")}}
    y = data["cells"]["original"]["tips"]
    y[:, :, 0] = [[0.2, 0.3], [0.4, 0.2]]
    data["cells"]["full"]["tips"][:, :, 0] = [[0.3, 0.28], [0.6, 0.15]]
    x = cell_deltas(data, "full")
    np.testing.assert_allclose(x, [[0.1, -0.02], [0.2, -0.05]])
    np.testing.assert_allclose(paired(data, "full"), [0.15, -0.035, 0.185])


def test_live_export_includes_each_history_and_both_goals():
    folder = Path("docs/poses")
    if not (folder / "switch.json").exists():
        pytest.skip("Optional matched comparison not exported")
    x = json.loads((folder / "switch.json").read_bytes())
    summary = json.loads(Path("results/foot-goal/summary.json").read_bytes())
    assert len(x["rows"]) == summary["bodies"]
    assert x["example"] == summary["example"]
    for i, row in enumerate(x["rows"]):
        data = json.loads((folder / row["file"]).read_bytes())
        assert data["index"] == i
        assert data["source"] == summary["hashes"][f"{i:03d}.npz"]
        values = np.array(
            [[[arm["mean"] for arm in cell] for cell in pair] for pair in data["histories"]]
        )
        assert values.shape == (2, 2, 3)
        delta = (values[:, :, 1] - values[:, :, 0]).mean(axis=0)
        np.testing.assert_allclose(
            [delta[0] - delta[1], delta[0], -delta[1]], summary["by_body"][i][:3], atol=1e-14
        )
        assert np.isclose(row["effect"], delta[0] - delta[1])
