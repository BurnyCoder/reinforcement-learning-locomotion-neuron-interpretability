"""Post hoc uncertainty check when each Ant goal is reused exactly once as a donor."""

from pathlib import Path

import numpy as np

from locomotion.runtime import read, seed
from supplement.replay import exact, trial


def interval(differences, donors):
    """Invert McDiarmid's two-sided inequality for paired binary contrasts.

    https://doi.org/10.1017/CBO9781107359949.008
    One independent reset can change its own contrast by two and the contrast
    receiving its goal by one. Hold the independent donor permutation fixed.
    """
    n = len(differences)
    ids = np.arange(n)
    if n < 2 or not np.array_equal(np.sort(donors), ids) or np.any(donors == ids):
        raise ValueError("Expected distinct donors, each used once and never its own recipient")
    if np.shape(differences) != (n,) or not np.isin(differences, [-1, 0, 1]).all():
        raise ValueError("Expected one difference of binary outcomes per pair")
    radius = 3 * np.sqrt(np.log(2 / 0.05) / (2 * n))
    return np.clip(np.mean(differences) + np.array([-radius, radius]), -1, 1).tolist()


def analyze():
    """Validate the actual assignment and assess what the per-step bonus measures."""
    root = Path("results/ant-sb3/test/trips")
    changes, donors, seeds = [], [], set()
    unhealthy = decisions = 0
    for i in range(256):
        original, shuffled = [read(root / f"{i:04d}-{arm}.json") for arm in ("actor", "shuffled")]
        for row in (original, shuffled):
            exact(
                [row["start_id"], row["body_seed"], row["goal_seed"]],
                [i, seed("test", i), seed("test", i, 1)],
            )
            exact(row["hit"], row["end_distance"] <= 0.2)
        exact(original["start_distance"], shuffled["start_distance"])
        seeds.update((original["body_seed"], original["goal_seed"]))
        changes.append(int(original["hit"]) - int(shuffled["hit"]))
        donors.append(shuffled["donor"])
        data = trial(root / f"{i:04d}.npz", original["trace_digest"])
        names = data["features"].tolist()
        health = data["physics"][:, names.index("healthy")]
        bonus = data["physics"][:, names.index("reward_survive")]
        exact(len(bonus), original["steps"])
        if len(bonus):
            exact(bonus, np.ones_like(bonus))
            unhealthy += int(np.sum(health == 0))
            decisions += len(bonus)
    n = len(changes)
    exact(len(seeds), 2 * n)
    # Check every assigned edge against the released single-cycle design.
    order = np.random.default_rng(seed("test", 0, 9)).permutation(n)
    exact(np.asarray(donors)[order], np.roll(order, 1))
    return {
        "post_hoc": True,
        "paired_starts": n,
        "unique_donors": len(set(donors)),
        "self_assignments": int(np.sum(donors == np.arange(n))),
        "mean_hit_gain": float(np.mean(changes)),
        "bounded_differences_95": interval(changes, donors),
        "original_decisions_with_unit_bonus": decisions,
        "of_which_unhealthy": unhealthy,
    }
