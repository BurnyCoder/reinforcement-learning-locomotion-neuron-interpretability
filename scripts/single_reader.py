"""Run or replay the isolated validation diagnostic described in the Ant experiment log."""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from supplement.single import diagnose

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-only", action="store_true", help="Verify saved requests without inference"
    )
    args = parser.parse_args()
    load_dotenv()
    diagnose(replay_only=args.replay_only)
