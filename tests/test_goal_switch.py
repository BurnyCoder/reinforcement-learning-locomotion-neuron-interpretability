"""Cross-check the export and the paper against every fresh body, including both histories."""

import json
from pathlib import Path

import numpy as np
import pytest

from publication.goal_switch import cell_deltas, paired


def test_reversal_signs_do_not_depend_on_control_origin():
    data = {"cells": {k: {"tips": np.zeros((2, 2, 4))} for k in ("original", "full")}}
    y = data["cells"]["original"]["tips"]
    y[:, :, 0] = [[0.2, 0.3], [0.4, 0.2]]
    data["cells"]["full"]["tips"][:, :, 0] = [[0.3, 0.28], [0.6, 0.15]]
    x = cell_deltas(data, "full")
    np.testing.assert_allclose(x, [[0.1, -0.02], [0.2, -0.05]])
    np.testing.assert_allclose(paired(data, "full"), [0.15, -0.035, 0.185])


def test_live_export_includes_each_history_and_both_goals():
    folder = Path("docs/poses")
    if not (folder / "switch.json").exists():
        pytest.skip("Optional matched comparison not exported")
    x = json.loads((folder / "switch.json").read_bytes())
    summary = json.loads(Path("results/foot-goal/summary.json").read_bytes())
    assert len(x["rows"]) == summary["bodies"]
    assert x["example"] == summary["example"]
    for i, row in enumerate(x["rows"]):
        data = json.loads((folder / row["file"]).read_bytes())
        assert data["index"] == i
        assert data["source"] == summary["hashes"][f"{i:03d}.npz"]
        values = np.array(
            [[[arm["mean"] for arm in cell] for cell in pair] for pair in data["histories"]]
        )
        assert values.shape == (2, 2, 3)
        delta = (values[:, :, 1] - values[:, :, 0]).mean(axis=0)
        np.testing.assert_allclose(
            [delta[0] - delta[1], delta[0], -delta[1]], summary["by_body"][i][:3], atol=1e-14
        )
        assert np.isclose(row["effect"], delta[0] - delta[1])


def test_scipy_reproduction_from_poses():
    """Derive the planned contrasts from saved qpos, then check SciPy paired intervals."""
    from scipy.stats import bootstrap

    p = Path("results/foot-goal")
    if not (p / "summary.json").exists():
        pytest.skip("Optional comparison not recorded")
    summary = json.loads((p / "summary.json").read_bytes())
    from posture.geometry import clearances, vertical

    def body(path):
        with np.load(path) as a:
            q = a["qpos"].reshape(-1, 15)
            steps = a["steps"]
            assert np.all(steps == 40)
            y = np.column_stack([clearances(q, vertical(q))[0], q[:, 2]]).reshape(2, 2, 20, 40, 5)
            return y.mean(3)

    x = np.stack([body(f) for f in sorted((p / "bodies").glob("*.npz"))])
    y = x.mean(1)
    diff = y[:, 0] - y[:, 1]

    def calc(t):
        e = t[:, 0, 2, 0] - t[:, 0, 0, 0]
        s = t[:, 1, 2, 0] - t[:, 1, 0, 0]
        return np.stack(
            (
                e - s,
                e,
                -s,
                diff[:, 2, 0] - diff[:, 4:12, 0].mean(1),
                diff[:, 2, 0] - diff[:, 12:, 0].mean(1),
            ),
            axis=1,
        )

    checks = calc(y)
    np.testing.assert_allclose(checks, summary["by_body"], atol=5e-14)
    trial = bootstrap(
        (checks,),
        np.mean,
        axis=0,
        n_resamples=10000,
        method="percentile",
        rng=np.random.default_rng([20261229, 901, 8, 999]),
    )
    for i, k in enumerate(summary["contrasts"]):
        c = summary["contrasts"][k]
        np.testing.assert_allclose(
            [trial.confidence_interval.low[i], trial.confidence_interval.high[i]], c["ci"], atol=1e-14
        )
        np.testing.assert_allclose(
            np.quantile(trial.bootstrap_distribution[i], 0.01), c["lower"], atol=1e-14
        )
