"""Rebuild the replay evidence table and the separate post hoc checks without model calls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
from locomotion.runtime import log, read, save_json
from supplement.forward_survival import survival
from supplement.goal_bound import analyze

OUT = Path("results/independent")


def report(evidence, sensitivity):
    """Keep the original pilot checks distinct from later sensitivity analyses."""
    ant = evidence["ant"]
    retired = ant["retired"]
    lines = [
        "# Controller replay measurements",
        "",
        (
            "[Interpretation](independent-controller-replays.md) · "
            "[Replay records](../../results/independent/controller_replays.json) · "
            "[Supplementary checks](../../results/independent/controller_controls.json)"
        ),
        "",
        "## CPU pilot",
        "",
        (
            "Ant uses two sets of goals with the same initial body states. Only the independent "
            "goal stream has saved study trajectories. The maximum difference covers both streams. "
            "Restored steps count additional unchanged transitions from a moving state."
        ),
        "",
        "| Controller | Starts | Decisions | Restored steps | Max motor difference |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, record in evidence.items():
        if key == "tolerance":
            continue
        for stream in ("independent", "coupled") if key == "ant" else ("pilot",):
            rows = record[stream]
            steps = sum(r["steps"] for r in rows)
            restored = sum(r["restored_steps"] for r in rows)
            lines.append(
                f"| {key} {stream} | {len(rows)} | {steps} | {restored} | "
                f"{record['max_abs']['action']:.6g} |"
            )
    swaps = sum(r["swaps"] for r in ant["independent"])
    goal = sensitivity["ant"]
    lo, hi = goal["bounded_differences_95"]
    lines += [
        "",
        (
            f"Ant whole-layer swaps reproduced donor commands in {swaps} comparisons. "
            f"The maximum difference was {ant['max_abs']['full_layer']:.6g}."
        ),
        "",
        (
            f"The retired implementation exceeded the {evidence['tolerance']:g} motor tolerance "
            f"on {retired['outside']} of {retired['steps']} decisions. Maximum absolute error "
            f"was {retired['max_abs']:.7g} for the retired implementation and "
            f"{ant['max_abs']['corrected_on_retired_inputs']:.7g} for the corrected one on the same inputs."
        ),
        "",
        "## Post hoc sensitivity checks",
        "",
        (
            f"The held-out Ant arrival advantage was {100 * goal['mean_hit_gain']:.2f} percentage points "
            f"({goal['paired_starts']} pairs, {goal['unique_donors']} distinct donors, "
            f"{goal['self_assignments']} self-assignments). The conservative 95% interval "
            f"allowing for goal reuse was [{100 * lo:.2f}, {100 * hi:.2f}] percentage points."
        ),
        "",
        (
            f"Every one of the original actor’s {goal['original_decisions_with_unit_bonus']} "
            f"held-out steps received the unit bonus, including {goal['of_which_unhealthy']} "
            "steps flagged as unhealthy."
        ),
        "",
        (
            "The table compares the original actor with each pilot control. Survival means "
            "reaching the step limit without falling. Swimmer cannot fall by design."
        ),
        "",
        (
            "| Task | Control | Pairs | Mean speed gain (units/s) | Survival wins | Losses | "
            "Survival gain (pp) | Simultaneous lower 95% bound (pp) |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task in ("hopper", "swimmer"):
        for arm, row in sensitivity[task].items():
            lower = row["post_hoc_lower_95"]
            bound = "N/A" if lower is None else f"{100 * lower:.2f}"
            lines.append(
                f"| {task} | {arm} | {row['pairs']} | {row['speed_gain']:+.5f} | {row['wins']} | "
                f"{row['losses']} | {100 * row['survival_gain']:.2f} | {bound} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    inputs = read(OUT / "controller_replays.json")
    checks = {"ant": analyze(), "hopper": survival("hopper"), "swimmer": survival("swimmer")}
    save_json(OUT / "controller_controls.json", checks)
    text = report(inputs, checks)
    Path("reports/reviews/independent-controller-table.md").write_text(
        text, encoding="utf-8", newline="\n"
    )
    log(text)
