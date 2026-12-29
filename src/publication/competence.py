"""Independent check of paired competence and the empirical distribution of first hits.

The denominator remains the entire split, including trials that never reached the
goal. Time zero and the last permitted decision are both valid arrival times.
See reports/preregistration.md and numpy.org/doc/stable/reference/random/generator.html.
"""

from collections import Counter
from xml.etree import ElementTree as ET

import numpy as np

from locomotion.runtime import COUNT, read, seed

ARMS = {
    "actor": ("Original", "#007567"),
    "shuffled": ("Shuffled goal", "#ae430e"),
    "random": ("Random", "#654aa3"),
    "zero": ("Zero", "#466576"),
}


def compare(folder, split, size):
    """Check all four starts, the goal cycle, first-hit limits and the paired bootstrap."""
    order = np.random.default_rng(seed(split, 0, 9)).permutation(size)
    donor = {n: order[j - 1] for j, n in enumerate(order)}
    rows = {arm: [] for arm in ARMS}
    for i in range(size):
        for arm in ARMS:
            row = read(folder / f"{i:04d}-{arm}.json")
            expected = (
                i,
                arm,
                seed(split, i),
                seed(split, i, 1),
                donor[i] if arm == "shuffled" else None,
            )
            meta = tuple(row[k] for k in ("start_id", "arm", "body_seed", "goal_seed", "donor"))
            start, end, t = row["start_distance"], row["end_distance"], row["steps"]
            if (
                meta != expected
                or not (0 <= t <= 1000)
                or (start <= 0.2) != (t == 0)
                or row["hit"] != (end <= 0.2)
                or (not row["hit"] and t != 1000)
                or start - end != row["progress"]
                or (arm != "actor" and start != rows["actor"][i]["start_distance"])
            ):
                raise ValueError(f"Trial identity, distance or time discrepancy for {arm} on {i}")
            rows[arm].append(row)

    steps = {arm: sorted(r["steps"] for r in group if r["hit"]) for arm, group in rows.items()}
    paired = np.array([[r["hit"] for r in rows[arm]] for arm in ("actor", "shuffled")], int)
    index = np.random.default_rng(20261229).integers(size, size=(10000, size))
    difference = paired[0] - paired[1]
    bounds = np.percentile(difference[index].mean(axis=1), [2.5, 97.5])
    pairs = np.bincount(2 * paired[0] + paired[1], minlength=4)
    return {
        "starts": size,
        "time_zero": steps["actor"].count(0),
        "success": {arm: len(times) / size for arm, times in steps.items()},
        "metrics": {
            arm: {
                k: float(np.mean([r[k] for r in group]))
                for k in ("unhealthy", "steps", "return", "progress")
            }
            for arm, group in rows.items()
        },
        "steps": steps,
        "pairs": dict(
            zip(("neither", "shuffled_only", "actor_only", "both"), pairs.tolist(), strict=True)
        ),
        "gain": float(difference.mean()),
        "ci": bounds.tolist(),
        "competent": bool(split == "test" and size == COUNT[split] and bounds[0] > 0),
    }


def verify(folder, summary):
    """Allow a plot only after reproducing the exact numerical summary."""
    if not summary["complete"] or summary["split"] != "test" or summary["starts"] != COUNT["test"]:
        raise ValueError("Expected complete held-out trials")
    result = compare(folder, "test", COUNT["test"])
    for key in ("metrics", "time_zero", "gain", "ci", "success", "competent"):
        if result[key] != summary[key]:
            raise ValueError(f"Archived control trials disagree with summary at {key}")
    return result


def arrival_chart(result):
    """Use a common linear scale in all four panels. Steps are right continuous."""
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": "1200",
            "height": "366",
            "viewBox": "0 0 1200 366",
            "role": "img",
            "aria-labelledby": "heading",
        },
    )
    n = result["starts"]
    label = f"Fraction reaching the goal by each decision across {n} matched starts"
    ET.SubElement(svg, "title", id="heading").text = label
    ET.SubElement(svg, "rect", width="1200", height="366", rx="14", fill="#f3f6f4")

    def text(x, y, value, size=18, color="#122f35", weight="400", align="start"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-family": "Arial, sans-serif",
                "font-weight": weight,
                "text-anchor": align,
            },
        ).text = value

    text(32, 40, "When does Ant first reach the scored goal?", 27, weight="700")
    text(1168, 39, f"Held out  /  {n} matched starts", 20, align="end")
    for x, label in [(0, "100%"), (90, "50%"), (180, "0%")]:
        text(66, 124 + x, label, 16, align="end")
    for i, (arm, (name, color)) in enumerate(ARMS.items()):
        left = 80 + 278 * i
        right = left + 246
        times = result["steps"][arm]
        text(left, 91, name, 20, color, "700")
        text(right, 91, f"{len(times)} / {n}", 19, color, "700", "end")
        for y in (118, 208, 298):
            ET.SubElement(svg, "path", d=f"M{left} {y}H{right}", stroke="#b8cdca", fill="none")
        curve = [f"M{left} 298"]
        count = 0
        for t, events in sorted(Counter(times).items()):
            count += events
            curve.append(f"H{left + 246 * t / 1000:.3f}V{298 - 180 * count / n:.3f}")
        curve.append(f"H{right}")
        ET.SubElement(
            svg, "path", d="".join(curve), stroke=color, fill="none", **{"stroke-width": "3.5"}
        )
        for t, align in ((0, "start"), (500, "middle"), (1000, "end")):
            text(left + 246 * t / 1000, 325, str(t), 16, align=align)
    text(
        600,
        353,
        "Decisions since reset, including arrivals before the first action",
        17,
        align="middle",
    )
    return ET.tostring(svg, encoding="unicode")
