"""Reproduce the local reader's calibration record, with no inference."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import ROOT, save_json
from publication.reader_audit import audit_calibration

if __name__ == "__main__":
    with np.load(ROOT / "validation/sample.npz", allow_pickle=False) as sample:
        result = audit_calibration(ROOT, sample["obs"])
    save_json(ROOT / "audit/calibration.json", result)
    print(json.dumps(result, indent=2))
