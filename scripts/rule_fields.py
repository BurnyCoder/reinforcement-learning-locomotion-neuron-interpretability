"""First freeze field selections. After the reader panel, score against exact reassignment."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.language import pin
from locomotion.runtime import log
from publication.blind import summary_hash
from supplement.field_inventory import comparison, freeze
from transfer.actor import KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "score"])
    parser.add_argument("key", choices=("ant-sb3", *KEYS))
    args = parser.parse_args()
    base = Path("results")
    root = (base if args.key == "ant-sb3" else base / "transfer") / args.key
    dest = base / "rule-fields" / args.key
    plan = freeze(root, dest, args.phase == "freeze")
    log(f"{args.key} fields {sum(map(bool, plan['selected']))}/{len(plan['selected'])} named")
    if args.phase == "score":
        out = comparison(root, plan)
        out["freeze"] = summary_hash(dest / "freeze.json")
        pin(dest / "summary.json", out)
        log(f"{args.key} field comparison {out['estimates']}")


if __name__ == "__main__":
    main()
