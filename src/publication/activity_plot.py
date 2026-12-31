"""Display the early Hopper activity at the original decision resolution.

These are unedited test trajectories. Equal episode length makes each point
comparable. The enlarged view includes the next three sample intervals and
retains a count of all later departures for every unit.
"""

from locomotion.rollouts import sample_index


def statement(row):
    """Check that the post hoc example changes in every trip before the second sample."""
    j = row["units"].index([1, 172])
    if row["reference"][j] != 0:
        raise ValueError("Check Hopper activation reference")
    starts = 0
    frames = []
    second = set()
    for data in row["splits"].values():
        record = next(p for p in data["timing"] if p["index"] == j)
        if (
            record["grid"] != 0
            or data["trips"][j] != data["starts"]
            or data["different"][j] != record["first_gap"]
            or sum(v for _, v in record["hits"]) != record["first_gap"]
        ):
            raise ValueError("The opening interval no longer explains the example")
        starts += data["starts"]
        frames.extend(t for t, _ in record["hits"])
        second.update(t for t, _ in record["gaps"])
    (stop,) = second
    if not 0 < min(frames) <= max(frames) < stop:
        raise ValueError("Expected changes between the initial observations")
    return (
        f"Hopper neuron L1 U172 had a positive response on every one of {starts:,} recorded "
        "discovery, validation and test trips. Across all trips, positive responses occurred only "
        f"within the range of decision indices {min(frames)} to {max(frames)}. "
        f"The sample went straight from index 0 to {stop}, so every recorded example sent to Qwen showed zero."
    )


def figure(row):
    """Give each unit the same time and frequency scales. Show all affected test units."""
    data = row["splits"]["test"]
    n = data["starts"]
    length, remainder = divmod(data["frames"], n)
    ticks = sample_index(length)[:4].tolist()
    if remainder or not all(p["gaps"] == [[ticks[1], n]] for p in data["timing"]):
        raise ValueError("This plot requires the same sampling schedule throughout")
    end = ticks[-1]
    left, step = 194, 7.4
    bottom = 127 + len(data["timing"]) * 104
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1130" height="{bottom + 61}" viewBox="0 0 1130 {bottom + 61}">',
        "<title>Hopper held-out activity missed by the fixed sampling grid</title>",
        '<rect width="100%" height="100%" fill="#f3f8f6"/>',
        '<g font-family="Arial, sans-serif" fill="#14353b">',
    ]

    def label(x, y, text, size=18, align="start", color="#14353b", bold=False):
        weight = "bold" if bold else "normal"
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{weight}">{text}</text>'
        )

    label(26, 37, "Hopper   /   Activity between sampled decisions", 27, bold=True)
    label(
        26,
        68,
        f"Bars show the share of {n} test trips with activity at each step. Orange lines mark the saved observations.",
        19,
    )
    label(25, 106, "Neuron", 18, bold=True)
    label(1028, 106, f"After step {end}", 18, "middle", bold=True)
    for t in ticks:
        label(left + t * step, 106, t, 18, "middle", "#923d17", True)
    for i, record in enumerate(data["timing"]):
        j = record["index"]
        layer, unit = row["units"][j]
        hits = dict(record["hits"])
        if (
            row["reference"][j] != 0
            or sum(hits.values()) != data["different"][j]
            or any(t < 0 or t >= length or not 0 < v <= n for t, v in hits.items())
            or record["grid"]
            or set(hits).intersection(sample_index(length))
        ):
            raise ValueError("Misaligned Hopper activity")
        later = sum(v for t, v in hits.items() if t > end)
        y = 124 + i * 104
        h = 78
        out.append(f'<g data-later="{later}">')
        label(25, y + 32, f"L{layer} U{unit}", 20, bold=True)
        label(25, y + 55, f"{data['trips'][j]}/{n} trips", 16, color="#475f65")
        for a, b in [(0, "100%"), (0.5, "50%"), (1, "0%")]:
            line = y + a * h
            label(left - 12, line + 5, b, 14, "end", "#475f65")
            out.append(f'<path d="M{left - 4} {line}h{step * (end + 1)}" stroke="#bfd3cc"/>')
        for t in ticks:
            out.append(
                f'<path d="M{left + step * t} {y}v{h}" stroke="#bf4b11" stroke-dasharray="5 3" stroke-width="2"/>'
            )
        for t, v in hits.items():
            if t <= end:
                height = h * v / n
                out.append(
                    f'<rect x="{left + step * t - 3:.2f}" y="{y + h - height:.3f}" width="6" height="{height:.3f}" fill="#007064"><title>Step {t}, {v}/{n} trips</title></rect>'
                )
        label(1028, y + 35, later, 23, "middle", bold=True)
        label(1028, y + 57, "active frames", 16, "middle", "#475f65")
        out.append("</g>")
    label(
        26,
        bottom + 9,
        f"Step is the decision index before the motor command. The first step is 0. The final index is {length - 1}.",
        17,
    )
    label(
        26,
        bottom + 35,
        "Each row includes all test trips. A trip can contribute more than one active frame.",
        17,
    )
    return "".join(out + ["</g></svg>"])
