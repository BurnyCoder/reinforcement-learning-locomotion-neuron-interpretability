"""Reconstruct Ant's first-hit counts on the movie clock without rerunning physics.

Both replication protocols stop at the first hit. A miss at the fixed horizon
stays in the denominator. The stored step counts exclude the common warmup.
See reports/ant-clamp-protocol.md and reports/ant-posture-protocol.md.
"""

import numpy as np

from sustained.design import FREE, HOLD, WARM

from .clip_notes import seconds

END = WARM + HOLD + FREE
# The protocols draw the same number of directions on every matched start.
DRAWS = 8


def by_time(steps, hits):
    """Count first arrivals through each decision, including exactly the last one."""
    if (
        steps.shape != hits.shape
        or not steps.size
        or hits.dtype != bool
        or steps.dtype.kind not in "iu"
        or np.any((steps < 1) | (steps > END - WARM))
        or np.any(steps[~hits] != END - WARM)
    ):
        raise ValueError("Invalid replication clocks or premature stop")
    # https://numpy.org/doc/stable/reference/generated/numpy.bincount.html
    bins = np.bincount(steps[hits].astype(int) + WARM, minlength=END + 1)
    counts = bins.cumsum()
    # Report the first observed crossing. No interpolation or extrapolation.
    crossings = np.flatnonzero(2 * counts >= steps.size)
    half = int(crossings[0]) if len(crossings) else None
    return {"total": steps.size, "counts": counts.tolist(), "half": half}


def first_hits(root, report, movies):
    """Read each already hash-checked reset once, retaining the study's original slots."""
    times, flags, names = [], [], None
    for i in range(report["n"]):
        with np.load(root / "replicate" / f"{i:03}.npz", allow_pickle=False) as record:
            labels = record["names"].tolist()
            if names is None:
                names = labels
            if names != labels or len(set(names)) != len(names):
                raise ValueError("Changed or duplicate intervention labels")
            times.append(record["steps"])
            flags.append(record["arrival"])
    steps, hits = np.stack(times), np.stack(flags)
    if steps.shape != (report["n"], len(names)) or hits.shape != steps.shape:
        raise ValueError("Incomplete replication table")
    curves = {}
    for j, (row, clip) in enumerate(zip(report["outcomes"], movies, strict=True)):
        if clip["name"] != "ant-" + row["candidate"]["name"] or clip["still"] != WARM + HOLD:
            raise ValueError("Mismatched film or release time")
        series = curves[clip["name"]] = {}
        # Equal numbers of draws give each reset equal weight. The film shows only draw zero.
        for arm, labels in (
            ("original", ["original"]),
            ("random", [f"{j}_random{i}" for i in range(DRAWS)]),
            ("full", [f"{j}_full"]),
        ):
            columns = [names.index(name) for name in labels]
            curve = by_time(steps[:, columns], hits[:, columns])
            if not np.isclose(
                curve["counts"][-1] / curve["total"], row["arms"][arm]["arrival"], rtol=0, atol=1e-12
            ):
                raise ValueError("Film curve differs from the original arrival result")
            series[arm] = curve
    return curves


def interpretation(rows):
    """Explain a specific contrast between the filmed start and all matched starts."""
    foot = next(r for r in rows if r["name"] == "foot")
    full = foot["timing"]["full"]
    if foot["clip"]["arrived"][-1] or full["counts"][-1] <= full["total"] / 2:
        raise ValueError("Revisit the timing example for this film selection")
    dt = seconds(foot["clip"])
    return (
        f"The foot-lift clip ends with orange still short of the goal. Across all {full['total']} starts, "
        f"{full['counts'][-1]} reached it with that edit. Half had arrived by {full['half'] * dt:.2f} s, "
        f"compared with {foot['timing']['original']['half'] * dt:.2f} s without the edit. "
        "We chose the clip for a typical change in foot height. Its ending was less common."
    )


def caption():
    """Keep the graphic's control definition consistent in the paper and gallery."""
    return (
        "Each curve shows the fraction of runs that reached the target by that point on the simulation clock. "
        f"Purple averages all {DRAWS} random directions per start. Each video shows just one. "
        "The times at right mark the first moment at which at least half had arrived. "
        "The two studies used different sets of starts near the same goal direction. "
        "These descriptive comparisons do not affect the movement tests."
    )
