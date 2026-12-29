"""Check sign, balance and blinding against the archived Ant prompt task."""

import numpy as np
import pytest

from locomotion import prompts as ant
from transfer.actor import KEYS
from transfer.prompts import calibration, observation, reader, writer
from transfer.tasks import FEATURES


@pytest.mark.parametrize("key", KEYS)
def test_signed_comparisons_and_prompt_boundaries(key):
    """Cover both directions of every selected comparison within every body."""
    obs = np.random.default_rng(42).standard_normal((300, len(FEATURES[key])))
    examples = list(calibration(key, obs))
    assert sum(len(t) for *_, t in examples) == 128
    signs = set()
    for rule, wrong, rows, truth in examples:
        name = rule.rsplit(" ", 1)[-1].removesuffix(".")
        column = FEATURES[key].index(name)
        direction = 1 if "larger" in rule else -1
        assert ("smaller" in wrong) == (direction == 1)
        assert np.sum(truth) == 0 and len(truth) % 8 == 0
        np.testing.assert_array_equal(
            direction * np.sign(rows[:, 0, column] - rows[:, 1, column]), truth
        )
        signs.add((column, direction))
        text = reader(key, rule, rows[:8])
        assert rule in text and wrong not in text and "response=" not in text
        # A leading space distinguishes the x field from vx, and y from vy.
        assert all(text.count(f" {label}=") == 16 for label in FEATURES[key])
        reference = ant.reader(rule, np.zeros((8, 2, len(ant.OBS_NAMES))))
        assert text.split("Which observation")[-1] == reference.split("Which observation")[-1]
    assert len(signs) == 2 * min(4, len(FEATURES[key]))
    request = writer(key, obs[:12], np.arange(12.0))
    assert request.count("response=") == 12
    assert request.split("The last column")[-1] == ant.writer([], []).split("The last column")[-1]
    assert "four-legged" not in request and "goal_dx" not in request
    with pytest.raises(ValueError):
        observation(key, np.r_[obs[0], 1.0])
    with pytest.raises(ValueError):
        list(calibration(key, np.zeros_like(obs)))
