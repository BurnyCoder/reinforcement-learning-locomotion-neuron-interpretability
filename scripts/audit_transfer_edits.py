"""Independently verify both intervention phases from an archived controller."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.transfer import NAMES
from publication.transfer_effect_audit import audit

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=NAMES)
    root = Path("results/transfer") / parser.parse_args().key
    result = audit(root)
    save_json(root / "audit/edits.json", result)
    log(str(result))
