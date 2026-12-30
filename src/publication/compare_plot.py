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


def overview(result, data):
    """Keep absolute test skill and the independent calibration task in separate columns."""
    ledger = data["ledger"]
    if not ledger["completed"] or not all(a["completed"] for a in ledger["transfer"]):
        return
    expected = list(LABELS)
    if ["ant"] + [d["key"] for d in data["transfer"]] != expected or [
        a["key"] for a in ledger["transfer"]
    ] != expected[1:]:
        raise ValueError("Incomplete or reordered policy comparison")
    checked = policy_intervals(data)
    positive = [label for label, _, low, _ in checked if low > 0]
    opposite = [label for label, _, _, high in checked if high <= 0]
    unclear = [label for label, _, low, high in checked if low <= 0 < high]
    practical = [label for label, _, low, _ in checked if low > 0.02]
    rows = []
    failures = 0
    for i, key in enumerate(expected):
        if i == 0:
            primary = data["rules"]
            comparison = data["secondary"]["comparisons"]
            calibration = ledger["calibration"]
        else:
            primary = data["transfer"][i - 1]["primary"]
            comparison = data["transfer"][i - 1]["secondary"]
            calibration = ledger["transfer"][i - 1]["calibration"]
        if not calibration["complete"]:
            raise ValueError("Unfinished reader calibration")
        failures += not calibration["passed"]
        rows.append(
            [
                LABELS[key],
                f"{primary['native']:.4f}",
                f"{primary['rotated']:.4f}",
                f"{comparison['linear']['native']:.4f}",
                *(f"{calibration['accuracy'][k]:.1%}" for k in ("exact", "wrong", "absent")),
            ]
        )
    if len(checked) != len(rows):
        raise ValueError("Missing or unaudited tree comparison")
    result.text(
        "How predictable was the activity? Tree and Linear predict ordinary neuron outputs on held-out trips. "
        "Mixed gives the same tree method random mixtures of each layer. Zero skill matches guessing the discovery mean. "
        "A score of one means zero squared error. The last three columns test Gemma separately on validation pairs "
        "with an exact rule, its reversal or no description."
    )
    result.table(["Controller", "Tree", "Mixed", "Linear", "Exact", "Reversed", "Absent"], rows)
    result.text(
        f"The paired interval favored individual neurons for {len(positive)} of {len(rows)} controllers "
        f"({', '.join(positive)}), favored mixtures for {', '.join(opposite)} and included zero for {', '.join(unclear)}. "
        f"The lower endpoint exceeded the proposed 0.02 margin for {', '.join(practical)}. "
        "These are separate comparisons on fixed checkpoints. They share tasks and cannot estimate prevalence across trained policies."
    )
    result.text(
        f"Ant illustrates why the two questions differ. Its native tree score of {rows[0][1]} exceeds the mixed score of "
        f"{rows[0][2]}, yet the native linear rule scores {rows[0][3]}. This last comparison is descriptive. "
        f"Gemma failed the calibration requirements for {failures} of {len(rows)} controllers. "
        "A failed reader leaves the quality of the explanations unresolved."
    )
