"""Aligned empirical first-arrival curves for the two Ant replication studies."""

from xml.etree import ElementTree as ET

from sustained.design import HOLD, WARM

from .clip_notes import seconds
from .film_arrivals import END
from .holds import unit

# Match the films. The legend and dashes also distinguish the three lines.
ARMS = (
    ("original", "Original", "#007465", ""),
    ("random", "Random", "#7056a1", "7 4"),
    ("full", "Held", "#bd4709", ""),
)
LABELS = {
    "hip": "Hip 1 rotation",
    "crouch": "Lower torso",
    "delay": "Less progress",
    "lean": "Torso tilt",
    "foot": "Foot 1 lift",
    "spring": "Body clearance",
    "sideways": "Rightward shift",
    "left": "Leftward shift",
    "rotation": "Torso rotation",
    "inversion": "Time inverted",
}


def figure(rows):
    """Plot all clips in evidence order, including both failed movement tests."""
    (dt,) = {seconds(row["clip"]) for row in rows}
    stride = 74
    bottom = 106 + stride * len(rows)
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1080",
        height=str(bottom + 37),
        viewBox=f"0 0 1080 {bottom + 37}",
    )
    ET.SubElement(
        root, "title"
    ).text = "Fraction of runs that reached the target by each time, and time to 50% arrival"
    ET.SubElement(root, "rect", width="100%", height="100%", fill="#f7faf8")
    page = ET.SubElement(
        root, "g", fill="#132e34", attrib={"font-family": "Arial, sans-serif", "font-size": "20"}
    )

    def label(x, y, text, color="#132e34", size=20, anchor="middle", weight="normal"):
        ET.SubElement(
            page,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            attrib={"text-anchor": anchor, "font-size": str(size), "font-weight": weight},
        ).text = text

    def x(step):
        return 277 + step * 394 / END

    label(26, 39, "Ant movement", size=24, anchor="start", weight="bold")
    label(26, 72, "In video order", color="#50686c", size=18, anchor="start")
    label(474, 39, "Reached the goal by time t", size=24, weight="bold")
    label(880, 39, "Half reached by", size=24, weight="bold")
    for step in (0, WARM + HOLD, 80, END):
        label(x(step), 82, f"{step * dt:g} s", size=17)
    for k, (_, name, color, dash) in enumerate(ARMS):
        cx = 762 + 114 * k
        ET.SubElement(
            page,
            "path",
            d=f"M{cx - 29} 58h58",
            stroke=color,
            attrib={"stroke-width": "4", "stroke-dasharray": dash or "none"},
        )
        label(cx, 84, name, color, 19, weight="bold")
    for j, row in enumerate(rows):
        top = 104 + stride * j
        label(26, top + 23, LABELS[row["name"]], anchor="start", weight="bold")
        label(26, top + 49, unit(row["candidate"]), color="#50686c", size=18, anchor="start")
        band = ET.SubElement(page, "g", attrib={"data-clip": row["clip"]["name"]})
        ET.SubElement(band, "path", d=f"M24 {top - 10}H1056", stroke="#d2dfdb")
        ET.SubElement(
            band,
            "rect",
            x=str(x(WARM)),
            y=str(top),
            width=str(x(HOLD) - x(0)),
            height="53",
            fill="#fae8c5",
        )
        for value in (0, 50, 100):
            y = top + 53 * (1 - value / 100)
            ET.SubElement(
                band, "path", d=f"M277 {y}h394", stroke="#c7d7d2" if value != 50 else "#91a6a4"
            )
            if value != 50:
                label(267, y + 5, f"{value}%", "#52646a", 15, "end")
        for k, (arm, _, color, dash) in enumerate(ARMS):
            curve = row["timing"][arm]
            counts = curve["counts"]
            # A horizontal run ends only at an observed arrival, with no interpolation.
            path = f"M277 {top + 53}"
            for step, count in enumerate(counts[1:], 1):
                if count != counts[step - 1]:
                    path += f"H{x(step):.2f}V{top + 53 * (1 - count / curve['total']):.2f}"
            ET.SubElement(
                band,
                "path",
                d=path + "H671",
                fill="none",
                stroke=color,
                attrib={"data-arm": arm, "stroke-width": "2.8", "stroke-dasharray": dash or "none"},
            )
            half = curve["half"]
            label(
                762 + 114 * k,
                top + 34,
                "—" if half is None else f"{half * dt:.2f} s",
                color,
                21,
                weight="bold",
            )
    label(
        26,
        bottom + 16,
        "Gold shading marks the hold. The middle line is 50%. Runs that miss the goal stay in the denominator.",
        color="#415d61",
        size=19,
        anchor="start",
    )
    return ET.tostring(root, encoding="unicode") + "\n"
