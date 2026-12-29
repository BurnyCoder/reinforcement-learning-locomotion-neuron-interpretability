"""Run one transfer phase in a dedicated process, never in the Ant workers."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transfer.actor import KEYS
from transfer.trials import STAGES, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("stage", choices=tuple(STAGES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    execute(args.key, args.stage)


if __name__ == "__main__":
    main()
