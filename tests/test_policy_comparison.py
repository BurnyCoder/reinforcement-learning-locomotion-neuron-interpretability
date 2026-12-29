"""Check the signed neuron-minus-rotation plot used on the project page and in the paper."""

from xml.etree import ElementTree as ET

import pytest

from publication.compare_plot import policy_intervals, policy_chart


def estimate(change):
    row = [change, change - 0.1, change + 0.1]
    return {
        "delta": change,
        "native": 0.3 + change,
        "rotated": 0.3,
        "ci": row[1:],
        "audit": {"overall": row},
    }


def test_negative_and_null_estimates_are_kept_and_order_is_fixed():
    before = estimate(0.06)
    before["reproduction"] = before.pop("audit")
    data = {
        "rules": before,
        "transfer": [
            {"key": "car-ars", "primary": estimate(-0.14)},
            {"key": "car-ppo", "primary": estimate(0)},
            {"key": "hopper"},
        ],
    }
    assert [row[1] for row in policy_intervals(data)] == [0.06, -0.14, 0]
    doc = ET.fromstring(policy_chart(data))
    dots = doc.findall(".//{*}circle")
    center = doc.find(".//{*}line[@id='reference']").attrib["x1"]
    assert dots[2].attrib["cx"] == center
    assert float(dots[1].attrib["cx"]) < float(center) < float(dots[0].attrib["cx"])
    data["transfer"][0]["primary"]["delta"] = 0.14
    with pytest.raises(ValueError):
        policy_intervals(data)


def test_no_experiment_is_no_figure():
    assert not policy_chart({"transfer": [{"key": "car-ars"}]})
