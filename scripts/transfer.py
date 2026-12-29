"""Run one transfer phase in a dedicated process, never in the Ant workers."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transfer.actor import KEYS, load
from transfer.trials import ROOT, STAGES, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("stage", choices=(*STAGES, "fit", "score"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    if args.stage in STAGES:
        execute(args.key, args.stage)
        return
    from transfer import ruleset

    root = ROOT / args.key
    if args.stage == "fit":
        ruleset.fit(root, args.key, load(args.key)[0], args.jobs)
    elif args.stage == "score":
        ruleset.compare(root, args.key, args.jobs)


if __name__ == "__main__":
    main()
