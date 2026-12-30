"""Adversarial checks for the shallow circuit with no released weights or reserved resets."""

import numpy as np
import pytest
import torch

from ars_circuit.fit import fit_target, predict, weights
from ars_circuit.model import Controller, candidates, controls, inventory
from ars_circuit.paths import edges, peers
from ars_circuit.stats import choose, estimate, lower_success, summarize
from transfer.actor import Actor


def tiny_actor(n=10):
    """Offer known paths of opposite sign with genuinely different input scales."""
    a = torch.arange(1, n + 1, dtype=torch.float32)
    return Actor(
        "car-ars",
        [
            (torch.stack((a / 11, -a / 9), dim=1), a / 10),
            ((a / 30 * (-1.0) ** a)[None, :], torch.tensor([0.01])),
        ],
        None,
    )


def toy():
    actor = tiny_actor()
    x = np.random.default_rng(42).normal(size=(120, 2))
    t = [actor.trace(row) for row in x]
    sample = {
        "obs": x,
        "start": np.arange(120) // 6,
        "h0": np.stack([r.hidden[0] for r in t]),
        "raw": np.stack([r.raw for r in t]),
        "action": np.stack([r.action for r in t]),
    }
    rules = [
        {
            "family": "affine",
            "terms": [["x", 0], ["x", 1]],
            "coef": [i / 10, i / 11, -i / 9],
            "nodes": 11,
            "scalars": 3,
        }
        for i in range(1, 11)
    ]
    return actor, sample, rules


def test_trip_balance_and_signed_hinge():
    np.testing.assert_allclose(weights(np.array([3, 5, 5, 5])), [0.5, 1 / 6, 1 / 6, 1 / 6])
    x = np.random.default_rng(26).normal(size=(140, 2))
    y = np.maximum(0.4 + abs(x[:, 1]) - 0.08 * x[:, 0], 0)
    w = weights(np.arange(len(y)))
    record = fit_target(x, y, w, x, y, w, "hidden")
    rule = record["rules"][record["selected"]]
    for r in record["rules"]:
        assert r["family"] == "tree" or r["nodes"] <= 15
        value = predict(r, x, "hidden")
        assert value.min() >= 0 and np.mean((value - y) ** 2) == pytest.approx(r["validation"])
    assert rule["family"] == "symbolic" and rule["scalars"] == 4
    np.testing.assert_allclose(predict(rule, x, "hidden"), y, atol=1e-10)
    flat = fit_target(x, np.zeros_like(y), w, x, np.zeros_like(y), w, "hidden")
    assert flat["selected"] == 0


def test_controls_and_costs():
    a, d, rules = toy()
    curve = candidates(a, d, rules)
    assert len(curve) == 22
    assert curve["fit-01"]["wire"] == [9]
    assert curve["partial-01"]["replace"] == [0]
    assert curve["partial-10"]["replace"] == list(range(10))
    assert curve["nominated"]["replace"] == [8]
    assert curve["top-two"]["replace"] == [8, 9]
    assert inventory(a, rules, curve["partial-01"])["original"] == 38
    assert inventory(a, rules, curve["fit-01"])["total"] == 5
    cfg = controls(a, d, rules, curve["fit-01"])
    assert cfg["random"]["wire"] != [9]
    assert cfg["shuffled"]["permute"] == [0]
    assert cfg["direct"]["tree"]["scalars"] <= 5
    assert controls(a, d, rules, curve["fit-10"])["random"] == curve["fit-10"]


def test_held_edit_is_in_response_space_and_fully_replaced_reads_no_actor():
    a, d, rules = toy()
    p = candidates(a, d, rules)
    reference = Controller(a, rules, {})
    selected = Controller(a, rules, p["fit-10"])
    x = d["obs"][1]
    assert reference.command(x) == a.trace(x).action[0]
    assert reference.command(x, 0.0) == pytest.approx(
        a.resume(0, np.where(np.arange(10) == 8, 0, a.trace(x).hidden[0]))[1][0]
    )
    before = selected.command(x)
    assert before == pytest.approx(reference.command(x), abs=1e-6)
    for layer in a.params:
        for tensor in layer:
            tensor.zero_()
    assert selected.command(x) == before
    assert Controller(a, rules, p["fit-01"]).command(x) == Controller(a, rules, p["fit-01"]).command(
        x, 0.0
    )


def test_edges_before_and_after_saturation():
    a, d, _ = toy()
    x, y = d["obs"][1], d["obs"][3]
    z = edges(a, x, y)
    assert z["single"].shape == (10,) and z["pair"].shape == (45,)
    assert z["residual"] < 1e-5
    direction = np.sign(float(a.trace(y).action[0]) - float(a.trace(x).action[0]))
    h = a.trace(x).hidden[0].copy()
    h[8] = a.trace(y).hidden[0][8]
    assert z["single"][8] == pytest.approx(
        (float(a.resume(0, h)[1][0]) - float(a.trace(x).action[0])) * direction, abs=1e-6
    )
    assert np.max(abs(z["raw_pair"])) < 1e-5
    assert np.max(abs(z["pair"])) > 0.001
    assert z["total"] >= z["net"]
    assert peers(a) == peers(a)
    for units in peers(a).values():
        assert 8 not in units and len(set(units)) == 4


def test_off_diagonals_not_ordinary_independent_intervals():
    # When all pairs tie the finite lower limit is still strictly negative.
    assert lower_success(0, 0, 128) == pytest.approx(0.025 ** (1 / 128) - 1)
    assert lower_success(0, 0, 32) < -0.05 < lower_success(0, 0, 128)
    assert lower_success(5, 1, 128) > lower_success(1, 5, 128)
    with pytest.raises(ValueError):
        lower_success(5, 5, 8)
    np.testing.assert_allclose(estimate(np.ones(9), "validation")["interval"], [1, 1])


def test_candidate_choice_and_failures():
    size = {"original": 0, "total": 6}

    def row(failed, error, scalars):
        return {"failed": failed, "error": {"mean": error}, "cost": {**size, "total": scalars}}

    records = {
        "partial-01": row([], 0.01, 20),
        "fit-01": row([], 0.03, 6),
        "fit-02": row(["delay"], 0.002, 4),
        "nominated": row([], 0.001, 4),
    }
    assert choose(records) == "fit-01"
    records["fit-01"]["failed"] = ["delay"]
    assert choose(records) == "partial-01"
    records["partial-01"]["failed"] = ["error"]
    assert choose(records) == "fit-02"
    records["fit-10"] = row([], 0.001, 2)
    assert choose(records, "partial", 10) == "partial-01"


def test_repeated_recipients_do_not_count_as_extra_starts():
    rows = [
        {
            "hit": True,
            "steps": 110,
            "score": 89.0,
            "error": 0.004,
            "projection": [0.0, 0.5],
            "delay": [3, 7],
        }
        for _ in range(128)
    ]
    rows[0] = {**rows[0], "projection": [], "delay": []}
    s = summarize(rows, rows, "validation", {"total": 10}, 41)
    assert s["matches"] == 127 and not s["failed"]
    assert s["projection"]["mean"] == 0.25 and s["delay"]["mean"] == 5
    # A perfect flag score cannot rescue the wrong intervention.
    changed = [dict(**{**r, "projection": [0.2, -0.25] if r["delay"] else []}) for r in rows]
    s = summarize(changed, rows, "validation", {"total": 41}, 41)
    assert set(s["failed"]) == {"size", "projection"}
    with pytest.raises(ValueError):
        summarize(rows[:-1], rows, "validation", {"total": 1}, 41)
