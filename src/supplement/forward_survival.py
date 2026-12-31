"""Rebuild forward speed and survival comparisons from the original pilot trajectories."""

from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from locomotion.runtime import read
from supplement.replay import exact, trial


def lower_advantage(wins, pairs):
    """Conservative simultaneous lower bound across the two Hopper pilot comparisons.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html
    Bound the chance of a strict win, treating every other outcome as a loss.
    """
    result = binomtest(wins, pairs, alternative="greater")
    return 2 * result.proportion_ci(confidence_level=1 - 0.05 / 2, method="exact").low - 1


def survival(key):
    """Validate all pairings and derive falls from the physical states."""
    root = Path("results/transfer") / key
    files = read(root / "pilot/summary.json")["files"]
    control = read(root / "controls/summary.json")
    rows = {arm: [] for arm in ("actor", "zero", "random")}
    starts = set()
    for i in range(32):
        baseline = None
        for arm, pairs in rows.items():
            path = f"{arm}/{i:04d}.npz"
            folder, digests = ("pilot", files) if arm == "actor" else ("controls", control["files"])
            data = trial(root / folder / path, digests[path])
            state = data["state"]
            n = len(state) - 1
            current = np.r_[data["seed"], state[0]]
            if baseline is None:
                baseline = current
                starts.add(int(data["seed"]))
            exact(current, baseline)
            # https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/hopper_v3.py
            fell = np.zeros(n, bool)
            if key == "hopper":
                x = state[1:]
                fell = ~(
                    (x[:, 1] > 0.7) & (np.abs(x[:, 2]) < 0.2) & (np.abs(x[:, 2:]) < 100).all(axis=1)
                )
            exact(data["fell"][1:], fell)
            exact(
                [fell[:-1].any(), fell[-1] or n == data["cap"], len(data["action"])], [False, True, n]
            )
            speed = (state[-1, 0] - state[0, 0]) / (n * data["dt"])
            pairs.append((speed, int(not fell[-1])))
    exact(len(starts), len(rows["actor"]))
    result = {}
    for arm in ("zero", "random"):
        speed, gain = (np.array(rows["actor"]) - np.array(rows[arm])).T
        exact(speed.mean(), control["contrast"][arm]["delta"])
        wins = int((gain == 1).sum())
        result[arm] = {
            "pairs": len(gain),
            "speed_gain": speed.mean(),
            "survival_gain": gain.mean(),
            "wins": wins,
            "losses": int((gain == -1).sum()),
            "post_hoc_lower_95": lower_advantage(wins, len(gain)) if key == "hopper" else None,
        }
    exact(control["contrast"]["pass"], all(x["speed_gain"] > 0 for x in result.values()))
    return result
