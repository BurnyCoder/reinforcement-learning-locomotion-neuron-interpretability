"""Run the same validation pairs singly. See reports/experiments/ant/reader-diagnostic.md.

The frozen reader checks the actual serving backend and template against a pre-pinned
manifest before it sends any question. Only the number of requested answers changes.
"""

import os
from pathlib import Path
from shutil import copyfile

import numpy as np

from locomotion import language
from locomotion.freeze import fingerprint, freeze
from locomotion.runtime import ROOT, log, read, save_json
from publication.reader_audit import audit_calibration

SINGLE = Path("results/ant-single")


def prepare(primary, output):
    """Reuse the validation observations without modifying the original experiment."""
    if primary.resolve() == output.resolve():
        raise ValueError("The diagnostic must have a separate output directory")
    reader = read(primary / "language/reader.json")
    validation = primary / "validation"
    summary = read(validation / "summary.json")
    sample = validation / "sample.npz"
    if (
        reader["batch_pairs"] != 8
        or not summary["complete"]
        or fingerprint(sample) != summary["sample_digest"]
    ):
        raise ValueError("Recheck the original batch size and validation data")
    language.pin(output / "language/reader.json", {**reader, "batch_pairs": 1})
    language.pin(output / "validation/summary.json", summary)
    # Private input copy. Only answer records and audits go into the second archive.
    copyfile(sample, output / "validation/sample.npz")


def paired_changes(original, single):
    """Compare corresponding signs of each variable without selecting a subgroup."""
    if (original["batch"], single["batch"]) != (8, 1) or len(original["panels"]) != 8:
        raise ValueError("Expected the archived eight-pair run and the single-pair follow-up")
    changes = []
    for first, second in zip(original["panels"], single["panels"], strict=True):
        identity = {k: first[k] for k in ("field", "higher_for")}
        if any(second[k] != v for k, v in identity.items()):
            raise ValueError("Signed rule order changed")
        changes.append(
            {
                **identity,
                "original": first["exact"],
                "single": second["exact"],
                "exact_change": second["exact"] - first["exact"],
            }
        )
    audits = {"original": original, "single": single}
    return {
        "interpretation": "Exploratory format sensitivity. Original H2 remains inconclusive.",
        "exact_change": single["accuracy"]["exact"] - original["accuracy"]["exact"],
        "invalid_positions": {k: 384 - v["valid"] for k, v in audits.items()},
        "reversal_changes": {k: 128 - v["reversed_equal"] for k, v in audits.items()},
        "groups": changes,
        "supplement_allowed": single["passed"],
    }


def diagnose(replay_only=False):
    """Send no test examples. Independently re-read all prompts and both sets of answers."""
    freeze(ROOT)
    prepare(ROOT, SINGLE)
    with np.load(ROOT / "validation/sample.npz", allow_pickle=False) as data:
        obs = data["obs"]
    original = audit_calibration(ROOT, obs)
    if original["passed"]:
        raise ValueError("This diagnostic is specific to the failed original calibration")
    if not replay_only:
        # The setting applies to this process alone. A restart verifies every saved request.
        os.environ["LLAMA_BATCH"] = "1"
        language.run(SINGLE, "calibrate")
    single = audit_calibration(SINGLE, obs)
    changes = paired_changes(original, single)
    save_json(SINGLE / "audit/calibration.json", single)
    save_json(SINGLE / "audit/change.json", changes)
    log({"single": single, "compared_with_original": changes})
    return changes
