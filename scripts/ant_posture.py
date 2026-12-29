"""Run one stage of reports/ant-posture-protocol.md including identity and freeze checks."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from posture.run import run
from posture.selection import SPLITS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*SPLITS, "freeze"])
    parser.add_argument("--jobs", type=int, default=5)
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error("Use a positive worker count")
    run(options.phase, options.jobs)
