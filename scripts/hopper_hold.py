"""Freeze the experiment, collect every complete test block and score paired effects."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hopper_hold.analysis import score
from hopper_hold.design import locked
from hopper_hold.experiment import run
from locomotion.runtime import log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "verify", "collect", "score"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.phase in ("freeze", "verify"):
        plan = locked(create=args.phase == "freeze")
        log(f"Hopper controls {plan['peers']} and {len(plan['seeds'])} locked starts")
    elif args.phase == "collect":
        run(args.jobs)
    else:
        data = score()
        log(f"Paired results {data['tests']}")
        log(f"Grid and sustained interventions {data['burst']}")


if __name__ == "__main__":
    main()
