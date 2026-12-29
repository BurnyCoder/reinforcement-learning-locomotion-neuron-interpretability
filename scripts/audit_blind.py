"""Reproduce the completed language panel from files only."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import ROOT, save_json
from publication.blind import audit

if __name__ == "__main__":
    result = audit(ROOT)
    save_json(ROOT / "audit/blind.json", result)
    print(json.dumps(result, indent=2))
