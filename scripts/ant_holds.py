"""Run one recorded phase from reports/ant-clamp-protocol.md."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sustained.design import COUNTS
from sustained.run_study import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*COUNTS, "freeze"])
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use a positive worker count")
    run(args.phase, args.jobs)
