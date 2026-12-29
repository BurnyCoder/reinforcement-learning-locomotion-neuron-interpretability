"""Pin a deliberately narrow reading of the written velocity rules before testing PPO."""

import numpy as np
import pytest

from publication.ppo_velocity import read_direction
from publication.velocity_claims import results


@pytest.mark.parametrize(
    ("rule", "sign"),
    [
        (
            "Response is larger (more positive) when velocity is negative, and smaller (more negative) when velocity is positive.",
            -1,
        ),
        ("Response is large negative if velocity is negative; positive if velocity is positive.", 1),
        ("Response is larger when velocity is positive and smaller when velocity is negative.", 1),
        (
            "Response is negative when velocity is positive or zero; response is positive when velocity is negative.",
            -1,
        ),
        (
            "Response follows the sign of velocity: positive velocity yields positive response, negative velocity yields negative response.",
            1,
        ),
        (
            "Response is positive when velocity is positive and position is positive; negative when velocity is negative.",
            None,
        ),
        ("Response is negative when velocity is negative; negative when velocity is positive.", None),
        (
            "Response is positive if velocity is positive. It is negative if velocity is negative at low speeds.",
            None,
        ),
        ("Response is positive if velocity is positive and negative if velocity is positive.", None),
        (
            "Response is positive if velocity is positive and negative if velocity is negative, except on the slope.",
            None,
        ),
        ("Response sign opposes velocity sign.", None),
        (
            "Response is larger when velocity is positive and smaller when velocity is negative. Uncertain.",
            None,
        ),
    ],
)
def test_language_is_conservative(rule, sign):
    assert read_direction(rule) == sign


def test_native_and_mixed_panels_are_distinct():
    v = np.ones((3, 256))
    t = np.ones((3, 128))
    v[:, 127] = -1
    v[:, 128] = [1, 0, -1]
    measured = results(v, t, "car-ppo", {127: -1, 128: 1})
    assert measured[127]["accuracy"] == 1 and measured[127]["tree"] == 0
    assert measured[128]["accuracy"] == 0.5 and measured[128]["tree"] is None
    with pytest.raises(ValueError):
        results(v, t, "car-ppo", {256: 1})
