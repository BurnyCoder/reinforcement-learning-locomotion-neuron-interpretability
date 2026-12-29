"""Single-start and aggregate tests for the descriptive long-trajectory checks."""

import numpy as np
import pytest

from publication.ablation import paired_differences, rotation_degrees, summarize_start


def test_recovery_uses_minimal_angle_and_not_quaternion_sign():
    base = np.array([1.0, 0, 0, 0])
    q = np.array([base, -base, [0, 1, 0, 0], [1, 0, 1, 0]])
    np.testing.assert_allclose(rotation_degrees(q, base), [0, 0, 180, 90], atol=1e-10)
    with pytest.raises(ValueError):
        rotation_degrees(np.zeros(4), base)


def test_paired_differences_preserve_shared_noise_and_weights():
    x = np.array([[0, 0.25, 0.25], [0.5, 0.75, 0.5]])
    result = paired_differences(x, np.array([0, 0.5]))
    np.testing.assert_equal(result[0], [0, 0, 0])
    np.testing.assert_equal(result[1], [0.25, 0.25, 0.25])
    np.testing.assert_equal(result[2], [0.125, 0, 0.25])


def fixture():
    """One unit, eight peers, eight perturbations and two directions from the same pose."""
    names = ("swap", "zero", "mean", "held_zero", "held_mean")
    arm = ["original", "goal"] + [k for k in names for _ in range(9)] + 8 * ["random"]
    n = len(arm)
    data = {
        "arm": np.array(arm),
        "layer": np.array([-1, -1] + [1] * (n - 2)),
        "unit": np.array([-1, -1] + list(range(9)) * len(names) + 8 * [0]),
        "horizon": np.full(n, 1000),
        "mu": np.zeros((2, n, 8)),
        "action": np.zeros((2, n, 8)),
        "recovery": np.zeros((2, n, 5)),
        **{
            key: np.zeros((2, n))
            for key in ("d5", "d25", "steps", "hit", "fallen", "negative", "outside")
        },
    }
    data["recovery"][:, :, 0] = 1
    data["steps"][:] = 1000
    data["hit"][1, 0] = data["hit"][0, 1] = 1
    data["steps"][1, 0] = data["steps"][0, 1] = 50
    data["hit"][0, 3] = 1
    data["steps"][0, 3] = 61
    data["action"][0, 2, 0] = 0.8
    return data, {"layer": 1, "unit": 0, "peers": list(range(1, 9))}


def test_grouping_and_per_motor_average():
    data, target = fixture()
    row = summarize_start(data, target)
    assert row["original"]["hit"] == row["goal"]["hit"] == 0.5
    assert row["swap_peers"]["hit"] == 1 / 16
    assert row["swap"]["action_mae"] == pytest.approx(0.05)
    assert row["swap"]["motor_mae"][0] == pytest.approx(0.4)
    data["hit"][0, 1] = 0
    with pytest.raises(AssertionError):
        summarize_start(data, target)


def test_pulse_and_held_have_identical_first_actions_and_never_omit_peers():
    data, target = fixture()
    data["action"][1, 11, 0] = 0.5
    with pytest.raises(AssertionError):
        summarize_start(data, target)
    data, target = fixture()
    data["unit"][4] = 17
    with pytest.raises(ValueError):
        summarize_start(data, target)


def test_aggregate_and_print_check_all_extended_arms():
    import typst

    from publication.ablation import aggregate, describe
    from publication.heldout import Results

    data, target = fixture()
    data["d25"][:, 1] = [1.0, 3.0]
    data["d25"][:, 2] = [0.0, 0.5]
    row = summarize_start(data, target)
    target["recovery"] = {k: {"hit": v["hit"]} for k, v in row.items()}
    target["extended"] = aggregate([row, row], target)
    assert target["extended"]["goal"]["shift25"] == [2.0] * 3
    assert target["extended"]["swap"]["shift25"] == [0.25] * 3
    assert target["extended"]["swap"]["versus_peers"] == [-1 / 16] * 3
    summary = Results()
    describe(summary, target)
    assert "Hold zero" in " ".join(summary.md)
    assert typst.compile("\n\n".join(summary.typ).encode()).startswith(b"%PDF")
    target["recovery"]["held_zero_peers"]["hit"] = 0.1
    with pytest.raises(AssertionError):
        aggregate([row], target)
