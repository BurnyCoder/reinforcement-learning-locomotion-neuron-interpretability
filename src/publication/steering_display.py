"""Display the first paired start, all candidates and both directions, without outcome-based selection."""

import numpy as np

from .effects import plot


def series(record, direction, name, layer=-1, unit=-1, draw=0):
    """The long-path axis stores only arms followed through arrival or the cap."""
    full = np.flatnonzero(record["horizon"] == 1000)
    mask = (
        (record["arm"] == name)
        & (record["layer"] == layer)
        & (record["unit"] == unit)
        & (record["draw"] == draw)
    )
    pick = np.flatnonzero(mask[full])
    if len(pick) != 1:
        raise ValueError(f"Expected exactly one full path for {layer}/{unit}/{name}/{draw}")
    i = full[pick[0]]
    path = record["long_xy"][direction, pick[0]]
    np.testing.assert_array_equal(path[:6], record["xy"][direction, i].astype(np.float32))
    n = int(record["steps"][direction, i])
    if not 0 < n <= 1000 or not np.all(path[n:] == path[n]):
        raise ValueError("Invalid stop time or inconsistent post-arrival padding")
    return {
        "xy": path[: n + 1].tolist(),
        "steps": n,
        "hit": bool(record["hit"][direction, i]),
        **{field: record[field][direction, i].tolist() for field in ("d5", "d25", "action")},
    }


def first_start(folder, result):
    """Full trajectories in float32 for plotting. Use original float64 projections in the readout."""
    if not result.get("audit", {}).get("verified"):
        raise ValueError("Display only the complete independently checked steering test")
    with np.load(folder / "start_000.npz") as f:
        record = {
            k: f[k]
            for k in (
                "arm",
                "layer",
                "unit",
                "draw",
                "horizon",
                "long_xy",
                "xy",
                "hit",
                "steps",
                "goals",
                "action",
                "d5",
                "d25",
                "hidden",
            )
        }
    views = []
    for d in (0, 1):
        conditions = []
        for c in result["candidates"]:
            i, j = c["layer"], c["unit"]
            conditions.append(
                {
                    "responses": record["hidden"][[d, 1 - d], i, j].tolist(),
                    "random": [series(record, d, "random", i, j, k) for k in range(8)],
                    **{
                        name: series(record, d, name, i, j)
                        for name in ("swap", "zero", "mean", "held_zero", "held_mean")
                    },
                }
            )
        views.append(
            {
                "goal": record["goals"][d].tolist(),
                "donor": record["goals"][1 - d].tolist(),
                "original": series(record, d, "original"),
                "candidates": conditions,
            }
        )
    return views


def control_plot(candidates):
    """Use one common scale. This figure only shows unadjusted two-sided intervals."""
    rows = []
    for c in candidates:
        tag = f"L{c['layer']} U{c['unit']}"
        for key, label in (("d5", tag), ("over_peers", "  − peers"), ("over_random", "  − random")):
            term = c["contrasts"][key]
            rows.append((label, term["mean"], *term["ci95"]))
    return plot("Steering   /   signed shift after five decisions", rows, highlight=False)
