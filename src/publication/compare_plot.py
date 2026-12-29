"""Display per-policy estimates of prediction skill without pooling across tasks."""

import numpy as np

from .effects import plot

LABELS = {
    "ant": "Ant",
    "car-ars": "Car · ARS",
    "car-ppo": "Car · PPO",
    "pointmass": "PointMass",
    "swimmer": "Swimmer",
    "hopper": "Hopper",
    "walker": "BipedalWalker",
}

CAPTION = (
    "Depth-three tree prediction skill for neurons minus random rotations. "
    "Each row uses a single pretrained controller. Car refers to MountainCar. "
    "Bars give pointwise 95% intervals over test starts and rotations. "
    "Positive values favor the original neurons. Different policies and tasks do not "
    "isolate the effect of a training algorithm."
)


def policy_intervals(data):
    """Report estimates only once the raw and bootstrap audit summaries agree."""
    rows = []
    observed = [("ant", data.get("rules"))] + [(r["key"], r.get("primary")) for r in data["transfer"]]
    for key, result in observed:
        if result is None:
            continue
        estimate = [result["delta"], *result["ci"]]
        check = result["reproduction" if key == "ant" else "audit"]["overall"]
        if not (
            np.allclose(estimate, check, rtol=0, atol=1e-10)
            and np.isclose(result["native"] - result["rotated"], estimate[0], rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Unverified prediction interval for {key}")
        rows.append((LABELS[key], *estimate))
    return rows


def policy_chart(data):
    """Leave unopened tests out of the picture. The adjacent ledger retains their status."""
    if not any(r.get("primary") for r in data.get("transfer", [])):
        return None
    return plot(
        "Prediction skill   /   neurons minus rotations by policy",
        policy_intervals(data),
        highlight=False,
    )
