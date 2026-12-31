"""Rebuild the independent review from primary evidence. Controller replay is opt-in."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def load(name):
    """Keep empirical values in results, never in the table template."""
    return json.loads(Path(f"results/independent/{name}.json").read_bytes())


def tables():
    """Place measured scope, control estimates and uncertainty beside the reviewer verdicts."""
    chain = load("evidence_chain")
    history = chain["history"]
    samples = [part for policy in chain["samples"].values() for part in policy.values()]
    trips = sum(s["trips"] for s in samples)
    duplicates = sum(s["repeated_initial_observations"] for s in samples)
    replays = load("controller_replays")
    pilots = [
        row
        for policy in replays.values()
        if isinstance(policy, dict)
        for phase in ("independent", "coupled", "pilot")
        for row in policy.get(phase, [])
    ]
    rules = load("rule_reconstruction")
    rows = [
        (
            f"Checked {sum(r['file_pins'] for r in history.values())} file references in {len(history)} "
            f"manifests, including references shared across studies. Matched {sum(s['rows'] for s in samples):,} "
            f"analysis rows to {trips:,} unmodified trajectories. Repeated initial observations across "
            f"splits within a policy numbered {duplicates}. Targeted CPU replay covered "
            f"{sum(x['steps'] for x in pilots):,} decisions in {len(pilots)} trajectories, including "
            "two goal protocols on the same Ant bodies."
        ),
        "",
        (
            "Native minus rotated prediction skill on held-out starts. Positive favors native units. "
            "Intervals are pointwise across controllers. Depth changes and symbolic alternatives are sensitivity checks."
        ),
        "",
        "| Transfer policy | Depth 3 | 95% interval | Depth 2 | Depth 4 | Linear | Symbolic |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, result in rules.items():
        if "methods" not in result:
            continue
        method = result["methods"]
        main = method["depth3"]
        lo, hi = main["ci"]
        comparisons = " | ".join(
            f"{method[k]['delta']:z.5f}" for k in ("depth2", "depth4", "linear", "symbolic")
        )
        rows.append(
            f"| [{key}](../../results/transfer/{key}/score/summary.json) | "
            f"{main['delta']:+.5f} | {lo:+.5f} to {hi:+.5f} | {comparisons} |"
        )
    names = rules["swimmer"]["fields"]["native"]
    lo, hi = names["ci"]
    rows.extend(
        [
            "",
            (
                f"The designated Swimmer field-name contrast was {100 * names['gain']:+.2f} percentage "
                f"points (95% interval {100 * lo:+.2f} to {100 * hi:+.2f})."
            ),
        ]
    )
    return "\n".join(rows)


def write_review():
    """Preserve all manual conclusions. Refuse ambiguous marker pairs."""
    path = Path("reports/reviews/independent-review.md")
    old = path.read_text(encoding="utf-8")
    start, end = "<!-- measured -->", "<!-- end-measured -->"
    if old.count(start) != 1 or old.count(end) != 1 or old.index(start) >= old.index(end):
        raise ValueError("Check review table boundaries")
    body = old.split(start)[0] + start + "\n" + tables() + "\n" + end + old.split(end)[1]
    if body != old:
        path.write_text(body, encoding="utf-8", newline="\n")


def main():
    """Run isolated Python processes under the locked environment, without collectors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Repeat the selected CPU controller pilots"
    )
    parser.add_argument(
        "--render", action="store_true", help="Regenerate paper, README tables and figures"
    )
    parser.add_argument(
        "--tables-only", action="store_true", help="Only update the cross-study review table"
    )
    args = parser.parse_args()
    if args.tables_only and (args.render or args.replay):
        parser.error("--tables-only cannot run other stages")
    if args.tables_only:
        return write_review()
    if not __debug__:
        raise RuntimeError("Run without -O so integrity assertions stay active")
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1",
        HIP_VISIBLE_DEVICES="-1",
        MUJOCO_GL="disable",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    checks = ["evidence_chain", "neuron_claims", "rule_reconstruction", "causal_claims", "film_levels"]
    if args.replay:
        checks.append("controller_replays")
    for script in [*(f"verify_{name}" for name in checks), "summarize_controller_replays"]:
        print(datetime.now(UTC).isoformat(), script, flush=True)
        subprocess.run([sys.executable, f"scripts/{script}.py"], check=True)
    write_review()
    if args.render:
        subprocess.run([sys.executable, "run.py", "report"], check=True)


if __name__ == "__main__":
    main()
