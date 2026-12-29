"""Use the registered PointMass correction without editing previously frozen files.

The unaltered signed-rule generator sees only the fixed first tenth of validation.
Reports/amendment-02.md documents the failure and the rule set before any answers.
"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import read, save_json
from transfer import lock, prompts
from transfer.trials import sample

ROOT = Path("results/transfer/pointmass")
DESIGN = ROOT / "validation/calibration-design.json"
SOURCES = [
    Path("reports/amendment-02.md"),
    Path("scripts/pointmass_transfer.py"),
    Path("src/supplement/pointmass_calibration.py"),
    DESIGN,
]


def prepared(data):
    """Fixed onset window without using success, motion, truth labels or predictions."""
    frame = data["frame"]
    first = np.flatnonzero(frame < 100)
    if not (
        data["obs"].shape == (4096, 4)
        and np.array_equal(data["start"][first], np.repeat(np.arange(128), 4))
        and np.array_equal(frame[first], np.tile([0, 32, 64, 97], 128))
    ):
        raise ValueError("Unexpected validation sample")
    return data["obs"][first]


def panel_data(data, generate):
    """Recompute all labels from strictly different printed values, counting signed zero as zero."""
    panels = list(generate("pointmass", prepared(data)))
    if len(panels) != 8:
        raise ValueError("Missing validation fields")
    for j, (rule, _, rows, key) in enumerate(panels):
        names = prompts.FEATURES["pointmass"]
        k = names.index(rule.split()[-1].rstrip("."))
        numbers = np.array([[float(f"{r[k]:.5f}") for r in pair] for pair in rows])
        actual = np.sign(numbers[:, 0] - numbers[:, 1]) * (1 if "larger" in rule else -1)
        if not (
            len(key) == 16
            and k == j // 2
            and np.array_equal(actual, key)
            and np.count_nonzero(key == 1) == 8
            and not (actual == 0).any()
        ):
            raise ValueError("Printed values do not identify the intended balanced choices")
    return panels


def record():
    """Preserve the initial failure and exact validation quantiles before asking the reader."""
    data = sample(ROOT, "validation")
    path = ROOT / "language/calibrate"
    if (
        (path / "calibration.json").exists()
        or any(p.is_dir() for p in path.iterdir())
        or DESIGN.exists()
    ):
        raise ValueError("Amend only before any answers")
    try:
        list(prompts.calibration("pointmass", data["obs"]))
    except ValueError as exc:
        error = str(exc)
        if "Insufficient varying physical fields" not in error:
            raise
    else:
        raise ValueError("The reported failure was not reproduced")

    def quantiles(x):
        bounds = np.quantile(x, [0.2, 0.8], axis=0).astype(x.dtype)
        return [[f"{v:.5f}" for v in column] for column in bounds.T]

    panels = panel_data(data, prompts.calibration)
    save_json(
        DESIGN,
        {
            "stage": "validation",
            "source": fingerprint(ROOT / "validation/sample.npz"),
            "original_error": error,
            "reader_answers_before_change": 0,
            "columns": prompts.FEATURES["pointmass"],
            "full": quantiles(data["obs"]),
            "onset": quantiles(prepared(data)),
            "frames": np.unique(data["frame"][data["frame"] < 100]),
            "pairs": sum(len(r[-1]) for r in panels),
        },
    )
    print(read(DESIGN))


@contextmanager
def adapter():
    """Scope the amendment to one process and include the added sources in that sole lock."""
    generation, original = prompts.calibration, lock.manifest

    def calibrate(key, obs):
        if key != "pointmass":
            return generation(key, obs)
        data = sample(ROOT, "validation")
        if (
            not np.array_equal(data["obs"], obs)
            or fingerprint(ROOT / "validation/sample.npz") != read(DESIGN)["source"]
        ):
            raise ValueError("Different validation observations")
        return iter(panel_data(data, generation))

    def manifest(root, prepare=False):
        result = original(root, prepare=prepare)
        if root.name == "pointmass":
            result["sha256"].update(lock.files_hash(SOURCES))
        return result

    try:
        prompts.calibration = calibrate
        lock.manifest = manifest
        yield
    finally:
        prompts.calibration, lock.manifest = generation, original
