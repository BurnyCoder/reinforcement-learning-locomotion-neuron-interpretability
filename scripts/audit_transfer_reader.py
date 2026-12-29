"""Check public transfer H2 tables after scoring, with no simulator or text requests."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import canonical_json
from locomotion.runtime import log, read, save_json
from publication.blind import _rows_and_labels, gains, summary_hash
from transfer.ruleset import panel
from transfer.trials import sample


def verify(root):
    """Use the frozen response transformation, then independently assign and grade labels."""
    language = root / "language"
    folder = language / "judge"
    summary = read(language / "summary.json")
    widths = read(root / "rules/summary.json")["widths"]
    if not (summary["complete"] and summary["replay_verified"] and summary["key"] == root.name):
        raise ValueError("Score and replay the whole reader panel first")
    data = sample(root, "test")
    rows, truth = _rows_and_labels(
        panel(root, root.name, data), data["start"], read(folder / "inputs.json")
    )
    np.testing.assert_array_equal(truth, read(folder / "truth.json")["labels"])
    answers = []
    for i in range(len(truth)):
        choice = read(folder / f"{i:04d}" / "choices.json")
        np.testing.assert_equal(choice["target"], i)
        answers.append(choice["choices"])
    if not np.isin(answers, [-1, 0, 1]).all():
        raise ValueError("Unrecognized answer")
    direct, shuffled, effects = gains(truth, np.array(answers), widths=widths)
    for i, unit in enumerate(read(language / "units.json")["units"]):
        np.testing.assert_equal(unit["target"], i)
        np.testing.assert_allclose(
            [unit["accuracy"], unit["shuffled_accuracy"]],
            [direct[i].mean(), shuffled[i].mean()],
            rtol=0,
            atol=1e-14,
        )
    np.testing.assert_equal(len(read(language / "units.json")["units"]), len(truth))
    passed = read(language / "calibrate/calibration.json")["summary"]["passed"]
    np.testing.assert_equal(summary["calibration"]["passed"], passed)
    for key, estimates in effects.items():
        row = summary[key]
        np.testing.assert_allclose([row["gain"], *row["ci95"]], estimates, rtol=0, atol=1e-13)
        if not passed and row["conclusion"] != "inconclusive":
            raise ValueError("Calibration failure must remain inconclusive")
    return {
        "verified": True,
        "source": summary_hash(language / "summary.json"),
        "targets": len(truth),
        "pairs": len(rows),
        "widths": widths,
        "calibrated": passed,
        "gain_and_ci": effects,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key", choices=[d.name for d in Path("results/transfer").iterdir() if d.is_dir()]
    )
    root = Path("results/transfer") / parser.parse_args().key
    record = verify(root)
    target = root / "audit/reader.json"
    save_json(target, record)
    canonical_json(target)
    log(f"{root.name} {record}")
