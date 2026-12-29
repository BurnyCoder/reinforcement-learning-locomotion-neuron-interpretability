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
    parser.add_argument(
        "stage",
        choices=(
            *STAGES,
            "fit",
            "freeze",
            "score",
            "steer-discovery",
            "steer-test",
            "llm-write",
            "llm-calibrate",
            "llm-judge",
            "llm-score",
        ),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    root = ROOT / args.key
    if args.jobs < 1 or (args.limit is not None and not args.stage.startswith("llm-")):
        parser.error("Use positive jobs and limit only for language runs")
    if args.stage == "freeze":
        from transfer.lock import create

        create(root)
        return
    if (root / "freeze.json").exists() and args.stage not in {
        "test",
        "steer-test",
        "score",
        "llm-judge",
        "llm-score",
    }:
        parser.error("This controller has already been frozen")
    if args.stage in STAGES:
        execute(args.key, args.stage)
        return
    if args.stage.startswith("llm-"):
        from transfer.text import run

        run(root, args.key, args.stage.removeprefix("llm-"), args.limit)
        return
    if args.stage.startswith("steer-"):
        from transfer.interventions import run

        run(root, args.key, args.stage.removeprefix("steer-"), args.jobs)
        return
    from transfer import ruleset

    if args.stage == "fit":
        ruleset.fit(root, args.key, load(args.key)[0], args.jobs)
    elif args.stage == "score":
        from transfer.lock import verify

        verify(root)
        ruleset.compare(root, args.key, args.jobs)


if __name__ == "__main__":
    main()
