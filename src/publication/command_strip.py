"""Display first-command counts on a common scale with the filmed example outlined."""

from xml.etree import ElementTree as ET

from .arrival_strip import LABELS
from .holds import unit


def caption():
    """State the denominator and avoid interpreting a rank as a force measurement."""
    return (
        "Each number counts starts on which that motor had the largest absolute command change "
        "between the held and original controllers. Each start counts once per row. "
        "Orange outlines mark the motor in the filmed trial. Darker cells mean more starts. "
        "The counts do not measure the size of the change."
    )


def interpretation(rows):
    """Distinguish a median physical effect from the motor pattern on the same trial."""
    foot = next(row["clip"]["signals"] for row in rows if row["name"] == "foot")
    counts = foot["counts"]
    most = counts.index(max(counts))
    m = foot["largest"]

    def name(i):
        return foot["motors"][i].replace("_", " ")

    return (
        "We chose each film for a movement close to the median. The motor commands can still be unusual. "
        f"In the foot-lift film, {name(m)} changed most on the first edited decision. "
        f"That happened on {counts[m]} of {sum(counts)} starts. "
        f"The most frequent motor was {name(most)} on {counts[most]} starts. "
        "The ring shows the foot being measured. A different leg can change how the body is supported."
    )


def figure(rows):
    """Use one linear color scale from zero starts to the full paired count."""
    records = [r["clip"]["signals"] for r in rows]
    (motors,) = {tuple(s["motors"]) for s in records}
    (total,) = {sum(s["counts"]) for s in records}
    step = 56
    height = 146 + step * len(rows)
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="1120",
        height=str(height),
        viewBox=f"0 0 1120 {height}",
        role="img",
    )
    ET.SubElement(root, "title").text = "Which motor changed most on the first decision?"
    ET.SubElement(root, "desc").text = caption()
    ET.SubElement(root, "rect", width="100%", height="100%", fill="#f7faf8")
    page = ET.SubElement(root, "g", attrib={"font-family": "Arial, sans-serif"})

    def label(parent, x, y, size=20, color="#14373c", anchor="middle", weight="normal"):
        return ET.SubElement(
            parent,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            attrib={"font-size": str(size), "text-anchor": anchor, "font-weight": weight},
        )

    label(
        page, 22, 38, 26, anchor="start", weight="bold"
    ).text = "Which motor changed most on the first decision?"
    label(page, 1095, 37, 19, anchor="end").text = f"Each row totals {total} starts"
    label(page, 22, 83, 19, anchor="start").text = "Movement and neuron"
    for j, key in enumerate(motors):
        label(page, 338 + j * 100, 83, 19, weight="bold").text = key.replace("_", " ").title()
    for i, (row, s) in enumerate(zip(rows, records, strict=True)):
        y = 97 + i * step
        group = ET.SubElement(page, "g", attrib={"data-clip": row["name"]})
        label(group, 22, y + 21, 20, anchor="start", weight="bold").text = LABELS[row["name"]]
        label(group, 22, y + 42, 17, color="#44626a", anchor="start").text = unit(row["candidate"])
        for j, k in enumerate(s["counts"]):
            f = k / total
            shade = (
                "#"
                + bytes(
                    round(a + (b - a) * f) for a, b in zip((233, 242, 241), (0, 82, 85), strict=True)
                ).hex()
            )
            rect = ET.SubElement(
                group,
                "rect",
                x=str(291 + 100 * j),
                y=str(y + 1),
                width="94",
                height="47",
                rx="5",
                fill=shade,
            )
            if j == s["largest"]:
                rect.attrib.update({"data-example": str(j), "stroke": "#c24c0d", "stroke-width": "4"})
            cell = label(
                group, 338 + 100 * j, y + 32, 21, "white" if f >= 0.64 else "#092225", weight="bold"
            )
            cell.set("data-count", str(k))
            cell.text = str(k)
    ET.SubElement(
        page,
        "rect",
        x="24",
        y=str(height - 34),
        width="24",
        height="18",
        rx="3",
        stroke="#c24c0d",
        fill="none",
        attrib={"stroke-width": "3"},
    )
    label(page, 62, height - 18, 19, anchor="start").text = "Motor highlighted for the filmed start"
    label(page, 1095, height - 18, 19, anchor="end").text = "Darker cells indicate more starts"
    return ET.tostring(root, encoding="unicode") + "\n"
