"""Geometry, scalar interventions and uncertainty for the prospective PointMass test."""

import numpy as np
import pytest

from supplement.point_design import angle, intervention, plan, streams, unit_stats
from supplement.point_stats import test_pair as evaluate_pair


def test_new_starts_avoid_every_reserved_split():
    seeds = streams()
    assert [len(seeds[k]) for k in ("pilot", "screen", "replicate")] == [2, 16, 128]
    assert len({seed for batch in seeds.values() for seed in batch}) == 146


def test_difference_of_means_cannot_replace_the_paired_orientation():
    np.testing.assert_allclose(angle([[1, 0], [0, 2]]), 90)
    np.testing.assert_allclose(angle([[1, 0], [-1, 0]]), 180)
    np.testing.assert_allclose(angle([[1, 0], [0, 0]]), 0)


def test_select_distinct_directions_and_penalize_inconsistent_drift():
    # The low-index tie wins. A stronger but parallel unit and a variable unit lose.
    activity = np.tile(np.arange(4.0)[:, None], (1, 500))
    activity[:, 1] = 0
    stats = unit_stats(activity)
    effects = np.zeros((4, 500, 2))
    effects[:, 0] = [4, 0]
    effects[:, 1] = [17, 0]
    effects[:, 2] = [4, 0]
    effects[:, 303] = [0, 2]
    effects[:, 4] = [0, 1.8]
    effects[0, 4] = [0, 55]
    candidates = plan(effects, stats)
    assert [c["index"] for c in candidates] == [0, 303]
    for c in candidates:
        assert len(set(c["peers"])) == 8 and not {0, 1, 303}.intersection(c["peers"])
        assert all((u < 300) == (c["index"] < 300) for u in c["peers"])
    effects[..., -1] = 0
    assert len(plan(effects, stats)) == 1


def test_hold_and_random_do_not_modify_the_source():
    h = np.array([0, 2, 3], np.float32)
    y, change = intervention(h, 1, 0.5)
    assert change == -1.5 and y[1] == 0.5 and h[1] == 2
    z, d = intervention(h, 1, 0.5, axis=np.array([0.6, 0.8, 0]), dose=change)
    assert d == change
    np.testing.assert_allclose(z - h, [-0.9, -1.2, 0], atol=1e-6)
    with pytest.raises(ValueError):
        intervention(h, 1, 0.5, axis=np.array([2.0, 0, 0]), dose=change)


def test_all_seven_contrasts_and_pairing():
    rng = np.random.default_rng(16)
    direction = np.eye(2)
    shift = np.tile(direction * 0.08, (128, 1, 1))
    other = np.zeros_like(shift)
    receipt = evaluate_pair(shift, other, other, direction)
    assert receipt["pass"] and len(receipt["tests"]) == 7
    assert receipt["example"] == 0 and receipt["tests"][-1]["mean"] == 90
    assert not evaluate_pair(shift, shift, other, direction)["pass"]
    assert not evaluate_pair(shift, other, shift, direction)["pass"]
    assert not evaluate_pair(shift * 0.01, other, other, direction)["pass"]
    shift[:, 1] = shift[:, 0]
    assert not evaluate_pair(shift, other, other, np.array([[1.0, 0.0], [1.0, 0.0]]))["pass"]
    shift[:, 1] = [0, 0.08]
    shift[:, 0, 0] = rng.normal(0.08, 0.02, 128)
    np.testing.assert_allclose(
        evaluate_pair(shift, other, other, direction)["tests"][0]["mean"], shift[:, 0, 0].mean()
    )
