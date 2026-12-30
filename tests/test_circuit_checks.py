"""Cross-check errors that would make a compact policy look better than it was."""

import numpy as np
import pytest

from publication.circuit_checks import check_success, trajectory, confirm_selection


def test_goal_ascent_requires_the_right_direction():
    x = [0.5, -0.001]
    q, stop, score = trajectory(x, np.array([0], np.float32))
    assert q.shape == (2, 2) and q[-1, 0] > 0.45 and not stop and score == 0.0
    q, stop, score = trajectory([0.449, 0.02], np.array([0.5], np.float32))
    assert stop and score == pytest.approx(99.975)
    with pytest.raises(ValueError):
        trajectory([0.449, 0.02], np.ones(2, np.float32))


def test_audit_catches_correlated_denominator_error():
    actions = np.array([0.25, 0.25])
    row = {"steps": 2, "hit": False, "score": -0.0125}
    assert check_success([-0.45, 0], actions, row, 2) == 2
    with pytest.raises(ValueError):
        check_success([-0.45, 0], actions, row, 3)
    with pytest.raises(ValueError):
        check_success([-0.45, 0], actions, {**row, "hit": True}, 2)


def test_failed_validation_cannot_be_repaired_by_extra_models():
    def model(fail, k, error):
        return {"failed": fail, "cost": {"total": k, "original": 0}, "error": {"mean": error}}

    record = {
        "fit-01": model(["projection"], 5, 0.01),
        "fit-02": model(["error"], 6, 0.06),
        "top-two": model([], 4, 0.0),
    }
    confirm_selection(record, "fit-01")
    with pytest.raises(ValueError):
        confirm_selection(record, "fit-02")
    record["fit-02"]["failed"] = []
    confirm_selection(record, "fit-02")
