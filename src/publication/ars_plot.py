"""Show both validation curves. Use identical axes within each metric and disclose bounds."""

from xml.etree import ElementTree as ET

CAPTION = (
    "Validation only. Teal replaces the least influential hidden functions first, keeping the "
    "original readout. Purple reconstructs with the most influential rules first and refits the "
    "readout. The horizontal axis counts substituted units for teal and retained rules for purple. "
    "Dashed lines mark acceptance thresholds. The outlined dot marks the frozen version. "
    "The last four panels use one-sided confidence limits, not averages."
)


def figure(d):
    """Use common linear scales including zero. The top strip shows every conjunction."""
    rows = d["validation"]
    labels = ["partial", "fit"]
    n = len(d["rules"])
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", width="1180", height="846", viewBox="0 0 1180 846"
    )
    ET.SubElement(root, "title").text = "MountainCar · validation before assessment"
    ET.SubElement(root, "desc").text = CAPTION

    def add(tag, **attrs):
        return ET.SubElement(root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(x, y, s, size=18, color="#143749", weight=500, anchor="start"):
        add(
            "text",
            x=x,
            y=y,
            fill=color,
            font_size=size,
            font_weight=weight,
            font_family="Arial, sans-serif",
            text_anchor=anchor,
        ).text = s

    def line(x1, y1, x2, y2, c, **kw):
        add("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=c, **kw)

    colors = ["#006f6b", "#7c43aa"]
    add("rect", width=1180, height=846, rx=18, fill="#f3f6f7")
    text(32, 42, "MountainCar   /   Which replacements passed validation?", 30, weight=700)
    for x, label, c in zip(
        [35, 443], ["Keep the original motor readout", "Fit a new motor readout"], colors, strict=True
    ):
        line(x, 77, x + 32, 77, c, stroke_width=5)
        text(x + 45, 84, label, 20, c, 700)
    text(1144, 84, "Frozen choice   " + d["choice"], 20, weight=700, anchor="end")

    def lower(r, key):
        return r[key]["lower"] if r[key] else None

    tests = [
        ("All conditions", "pass or fail", None, None),
        (
            "Stored scalars",
            "lower is better",
            lambda r: r["cost"]["total"],
            rows["original"]["cost"]["total"],
        ),
        ("Action error", "upper limit, % of range", lambda r: 100 * r["error"]["upper"], 5),
        (
            "Arrival difference",
            "lower limit, percentage points",
            lambda r: 100 * r["success_lower"],
            -5,
        ),
        ("Command toward donor", "lower limit, motor units", lambda r: lower(r, "projection"), 0),
        ("Delay after suppression", "lower limit, decisions", lambda r: lower(r, "delay"), 0),
    ]
    for j, (title, note, metric, threshold) in enumerate(tests):
        x, y = 20 + (j % 2) * 576, 108 + (j // 2) * 232
        add("rect", x=x, y=y, width=564, height=220, rx=12, fill="white")
        text(x + 20, y + 28, title, 21, weight=700)
        text(x + 542, y + 28, note, 16, "#496378", anchor="end")
        left, right = x + 88, x + 537
        top, bottom = y + 52, y + 178

        def at(i, left=left, right=right):
            return left + (i - 1) * (right - left) / (n - 1)

        for i in [1, *range(4, n + 1, 4)]:
            line(at(i), top, at(i), bottom, "#dfe8eb")
            text(at(i), bottom + 26, str(i), 17, anchor="middle")
        if not metric:
            for k, (label, color) in enumerate(zip(labels, colors, strict=True)):
                cy = top + 26 + 60 * k
                text(left - 20, cy + 6, ["Keep", "Refit"][k], 17, color, 700, "end")
                for i in range(1, n + 1):
                    key = f"{label}-{i:02d}"
                    cx = at(i)
                    if key == d["choice"]:
                        add("circle", cx=cx, cy=cy, r=14, fill="none", stroke="#142e3c", stroke_width=2)
                    if rows[key]["failed"]:
                        for sign in (-1, 1):
                            line(
                                cx - 6, cy - 6 * sign, cx + 6, cy + 6 * sign, "#9baab3", stroke_width=3
                            )
                    else:
                        add("circle", cx=cx, cy=cy, r=8, fill=color)
            continue

        def point(key, metric=metric):
            return metric(rows[key])

        values = [point(f"{g}-{i:02d}") for g in labels for i in range(1, n + 1)]
        numbers = [0.0, threshold, *[v for v in values if v is not None]]
        scale = max(max(numbers) - min(numbers), 1e-6)
        lo, hi = min(numbers) - 0.07 * scale, max(numbers) + 0.07 * scale

        def level(a, bottom=bottom, top=top, lo=lo, hi=hi):
            return bottom - (bottom - top) * (a - lo) / (hi - lo)

        ticks = [threshold]
        for a in [0, min(numbers), max(numbers)]:
            if all(abs(level(a) - level(b)) >= 19 for b in ticks):
                ticks.append(a)
        for a in ticks:
            t = level(a)
            c = "#a7480b" if a == threshold else "#496378"
            line(
                left,
                t,
                right,
                t,
                "#bd5e16" if a == threshold else "#cddce1",
                stroke_dasharray="6 4" if a == threshold else "none",
                stroke_width=1.5,
            )
            text(left - 12, t + 5, f"{a:.3g}", 16, c, anchor="end")
        for g, color in zip(labels, colors, strict=True):
            previous = None
            for i in range(1, n + 1):
                key = f"{g}-{i:02d}"
                a = point(key)
                if a is None:
                    previous = None
                    continue
                here = at(i), level(a)
                if previous:
                    line(*previous, *here, color, stroke_width=2.3)
                add("circle", cx=here[0], cy=here[1], r=4.5, fill=color)
                if key == d["choice"]:
                    add(
                        "circle",
                        cx=here[0],
                        cy=here[1],
                        r=9,
                        fill="none",
                        stroke="#142e3c",
                        stroke_width=2,
                    )
                previous = here
    text(
        590,
        831,
        "Units replaced (teal) or rules used (purple)   ·   dot = pass, × = fail in the first panel",
        18,
        anchor="middle",
    )
    return ET.tostring(root, encoding="unicode")
