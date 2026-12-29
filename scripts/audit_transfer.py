"""Check a recorded transfer split without loading an agent, simulator or text model."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import log, save_json
from publication.transfer import NAMES, TRIALS
from publication.transfer_audit import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=NAMES)
    parser.add_argument("stages", nargs="+", choices=TRIALS)
    args = parser.parse_args()
    root = Path("results/transfer") / args.key
    for stage in args.stages:
        result = audit(root, stage)
        save_json(root / "audit" / f"{stage}.json", result)
        log(str(result))


if __name__ == "__main__":
    main()
