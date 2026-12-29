"""Use the prespecified Swimmer decision, including point estimates close to zero."""

import pytest

from publication.field_report import finding


@pytest.mark.parametrize(
    ("gain", "limits", "wording"),
    [
        (-0.01, [-0.02, 0.001], "interval includes zero"),
        (-0.01, [-0.02, -0.003], "goes against"),
        (0.01, [-0.02, 0.03], "unresolved"),
        (0.01, [0.001, 0.02], "supports the prediction"),
    ],
)
def test_field_report_uses_the_two_arms_and_interval(gain, limits, wording):
    estimate = {"accuracy": 0.5 + gain, "shuffled": 0.5, "gain": gain, "ci95": limits}
    study = {"key": "swimmer", "estimates": {"native": estimate}}
    text = finding([study])
    assert wording in text and "50.00% with shuffled lists" in text
    assert ("includes zero" in text) == (limits[0] <= 0 <= limits[1])
    assert "pending" in finding([{**study, "key": "hopper"}])
