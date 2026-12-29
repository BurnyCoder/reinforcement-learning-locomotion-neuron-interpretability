"""Check that partial and failed stages stay visible without becoming scientific outcomes."""

from pathlib import Path

import numpy as np
import pytest
from publication.transfer import agent, attach, response_rule, sections

from locomotion.runtime import read, save_json
from publication.ledger import progress_table, rollup


def test_source_only_reports_no_inference(tmp_path):
    root = tmp_path / "results"
    src = read(Path("results/sources/transfer.json"))
    save_json(root / "sources/transfer.json", src)
    data = rollup(root / "ant-sb3")
    assert len(data["transfer"]) == 6
    row = data["transfer"][0]
    assert row["name"] == "MountainCar ARS" and row["widths"] == [16]
    assert not row["completed"] and row["inventory"] == 0 and row["phase"] == "Awaiting pilot"
    assert "0 of 7" in progress_table(data)
    study = {"ledger": data}
    attach(root / "ant-sb3", study)
    md, typ = sections(study)
    assert not typ and "Awaiting pilot" in "\n".join(md)


def test_partial_writer_width_and_marker(tmp_path):
    spec = read(Path("results/sources/transfer.json"))[0]
    r = tmp_path / "car-ars"
    save_json(r / "language/write/0016.json", {"seconds": 2, "finish": "length", "text": ""})
    row = agent(r, spec)
    assert row["writer"]["count"] == 1 and row["writer"]["valid"] == 0
    assert row["writer"]["eta_hours"] == pytest.approx(31 * 2 / 3600)
    assert row["phase"] == "Writing" and not row["completed"]
    save_json(r / "language/write/0032.json", {"seconds": 0})
    with pytest.raises(ValueError):
        agent(r, spec)


def test_transfer_rule_uses_physical_fields_and_original_activation_scale():
    tree = {
        "feature": [1, -2, -2],
        "threshold": [-0.125, -2.0, -2.0],
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "value": [0.0, -1.0, 2.0],
    }
    lines = response_rule(tree, 3.0, 0.5, ["position", "velocity"])
    assert "velocity <= -0.125" in lines and "2.5" in lines and "4.0" in lines
    assert response_rule(None, np.float64(3), 0.0, ["x"]) == "activation = 3.0"
    with pytest.raises(ValueError):
        response_rule(None, 0.0, 1.0, ["x"])
