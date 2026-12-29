"""Check numerical reporting on deliberately small, fully specified arrays."""

import numpy as np
import pytest

from publication.heldout import criterion, evidence, paired_means, per_neuron, tree_response


def test_predeclared_endpoints_are_strict():
    """Touching zero fails support. The practical threshold also uses strict inequality."""
    assert criterion([0.0, 0.1]) == ("inconclusive", False)
    assert criterion([-0.1, 0.0]) == ("contradicted", False)
    assert criterion([0.02, 0.04]) == ("supported", False)
    assert criterion([0.02001, 0.04]) == ("supported", True)


def test_native_rule_audit_honors_float32_and_weighted_trips():
    tree = {
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "feature": [0, -2, -2],
        "threshold": [1.0, -2.0, -2.0],
        "value": [0.0, -1.0, 1.0],
    }
    guesses = tree_response(tree, np.asarray([[1.0 + 1e-10], [2.0], [3.0]]))
    np.testing.assert_equal(guesses, [-1.0, 1.0, 1.0])
    # First trip has one frame. Second trip has two. Both have total weight 1/2.
    truth = np.array([[-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    prediction = np.column_stack((guesses, np.zeros(3)))
    scores, pooled = per_neuron(truth, prediction, np.array([0, 1, 1]))
    assert scores == [0.0, None]
    assert pooled == 0.0


def test_average_random_draws_within_each_target():
    """One unit has two controls, the other only one. Neither gets extra weight."""
    data = {
        "arm": np.array(["random", "swap", "swap", "random", "random"]),
        "layer": np.zeros(5, int),
        "unit": np.array([0, 1, 0, 1, 0]),
        "d5": np.array([[2.0, 1.0, 4.0, 3.0, 6.0], [8.0, 3.0, 0.0, 5.0, 4.0]]),
    }
    np.testing.assert_allclose(paired_means(data, 2), [[2.0, 2.0], [5.0, 4.0]])
    data["arm"][1] = "random"
    with pytest.raises(ValueError):
        paired_means(data, 2)


def test_missing_or_unqualified_language_cannot_support_a_claim():
    assert evidence({}) == ([], [])
    item = {
        "gain": 0.02,
        "ci95": [0.01, 0.04],
        "accuracy": 0.52,
        "shuffled_accuracy": 0.5,
        "untied_accuracy": 0.6,
        "no_description_accuracy": 0.5,
        "ties": 7,
        "valid_fraction": 1.0,
        "wrong_n": 0,
        "wrong_accuracy": None,
        "sparse_n": 0,
        "sparse_accuracy": None,
        "conclusion": "inconclusive",
    }
    data = {
        "language": {
            "native": item,
            "rotated": item,
            "difference": item,
            "complete": True,
            "calibration": {"passed": False},
        }
    }
    md, typ = evidence(data)
    for output in (md, typ):
        assert "inconclusive" in " ".join(output)
        # Keep the precision needed to distinguish the nearly equal shuffled and actual accuracies.
        assert f"{item['accuracy']:.3%}" in " ".join(output)
        assert f"{item['shuffled_accuracy']:.3%}" in " ".join(output)


def test_joint_results_compile_with_synthetic_data_only():
    """Make sure the paper can show failed controls before unsealing any observations."""
    import typst

    estimate = {"mean": 0.0, "lower": -0.02, "ci95": [-0.01, 0.01], "nonzero": 6}
    candidate = {
        "layer": 2,
        "unit": 12,
        "supported": False,
        "jointly_inactive": 4,
        "sign_accuracy": 0.6,
        "shuffled_accuracy": 0.5,
        "contrasts": dict.fromkeys(("prediction", "d5", "over_peers", "over_random"), estimate),
    }
    primary = {
        "ci": [-0.01, 0.05],
        "delta": 0.02,
        "native": 0.5,
        "rotated": 0.48,
        "rotation_sd": 0.014,
        "layer_scores": [[0.5, 0.47, 0.49]],
        "active_per_layer": [5],
        "newly_variable": [1],
        "starts": 12,
        "rotations": 2,
    }
    arms = ("actor", "random", "shuffled", "zero")
    metrics = {"steps": 6, "progress": 0.6, "unhealthy": 0.2, "return": -0.8}
    md, typ = evidence(
        {
            "test": {
                "complete": True,
                "success": dict.fromkeys(arms, 0.6),
                "starts": 12,
                "ci": [-0.02, 0.05],
                "gain": 0.01,
                "time_zero": 1,
                "competent": False,
                "metrics": dict.fromkeys(arms, metrics),
            },
            "rules": primary,
            "steering": {
                "inference_ready": True,
                "candidates": [candidate],
                "low_sensitivity": True,
                "goal_interval": estimate,
                "pulse_interval": estimate,
            },
            "secondary": {
                "rotations": 2,
                "comparisons": {"no_goal": primary},
                "first_layer_random_relu": {**primary, "random": 0.4, "mean_abs_frequency_gap": 0.005},
            },
        }
    )
    assert "criteria unmet" in " ".join(md)
    assert "inconclusive" in " ".join(md)
    assert typst.compile("\n\n".join(typ).encode()).startswith(b"%PDF")
