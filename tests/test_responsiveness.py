"""Check sign reversal, equivalent arms and paired uncertainty on synthetic trajectories."""

import numpy as np
import pytest

from publication.responsiveness import projected, summarize


def fixture():
    """Each direction moves exactly one unit toward the alternative in the first step."""
    goal = np.array([[3.0, 0.0], [3.0, 2.0]])
    positions = np.zeros((2, 5, 6, 2))
    positions[0, 1:, 1:, 1] = 1.0
    positions[1, 1:, 1:, 1] = -1.0
    positions[:, 2] = 0.0
    positions[0, 1, 2:, 1] = 2.0
    positions[1, 1, 2:, 1] = -2.0
    return {
        "arm": np.array(["original", "goal", "sham", "whole", "whole"]),
        "xy": positions,
        "goals": goal,
        "action": np.zeros((2, 5, 2)),
        "d5": np.tile([0.0, 2.0, 0.0, 1.0, 1.0], (2, 1)),
    }


def test_paired_arms_and_contrasts():
    result = projected(fixture())
    np.testing.assert_equal(result, [[0, 1, 1, 1, 1, 1], [0, 1, 2, 2, 2, 2]])
    stats = summarize(np.stack([result, result * 2, result * 3]))
    assert stats["pulse"]["mean"][-1] == 2.0
    assert stats["held"]["mean"][-1] == 4.0
    assert stats["held_minus_pulse"]["mean"][-1] == 2.0
    assert stats["held_minus_pulse"]["low"][1] == 0.0
    assert stats["starts"] == 3


def test_bad_original_projection_or_diverged_first_action_rejected():
    record = fixture()
    record["d5"][1, 1] = -2.0
    with pytest.raises(AssertionError):
        projected(record)
    record = fixture()
    record["action"][0, 1, 0] = 0.1
    with pytest.raises(AssertionError):
        projected(record)
