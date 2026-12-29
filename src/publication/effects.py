"""Common-scale interval graphics for the paper and the public evidence archive.

All estimates, including uncertain or negative values, are shown. The reference
and optional tolerance share exactly the same coordinate map as the estimates.
"""

import math
from xml.etree import ElementTree as ET


def plot(title, rows, margin=None, highlight=True):
    """Render a signed horizontal interval plot with a numeric column for replication."""
    marks = [0.0] if margin is None else [0.0, margin]
    if not rows or any(lo > hi for _, _, lo, hi in rows):
        raise ValueError("Missing or reversed interval")
    values = marks + [v for _, *triple in rows for v in triple]
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite interval")
    span = max(values) - min(values) or 0.1
    low, high = min(values) - span * 0.08, max(values) + span * 0.08

    def x(v):
        return f"{187 + (v - low) / (high - low) * 613:.4f}"

    height = 145 + 52 * len(rows)
    doc = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": "1216",
            "height": str(height),
            "viewBox": f"0 0 1216 {height}",
            "role": "img",
            "aria-labelledby": "heading",
        },
    )
    ET.SubElement(doc, "title", id="heading").text = title
    ET.SubElement(doc, "rect", width="1216", height=str(height), rx="14", fill="#f3f6f4")

    def label(left, top, value, size=20, color="#122f35", bold=False, anchor="start"):
        ET.SubElement(
            doc,
            "text",
            x=str(left),
            y=str(top),
            fill=color,
            **{
                "font-size": str(size),
                "font-family": "Arial, sans-serif",
                "font-weight": "700" if bold else "400",
                "text-anchor": anchor,
            },
        ).text = value

    label(26, 38, title, 26, bold=True)
    label(1190, 38, "Estimate and 95% interval", 20, anchor="end")
    if highlight:
        ET.SubElement(doc, "rect", x="18", y="58", width="1180", height="52", fill="#e1eeea", rx="7")
    for value, identifier, color in zip(marks, ["reference", "margin"], ["#243f45", "#aa4816"]):
        ET.SubElement(
            doc,
            "line",
            id=identifier,
            x1=x(value),
            x2=x(value),
            y1="58",
            y2=str(height - 40),
            stroke=color,
            **{"stroke-width": "2", "stroke-dasharray": "6 5" if identifier == "margin" else "0"},
        )
    for i, (name, estimate, lo, hi) in enumerate(rows):
        y = 84 + i * 52
        emphasized = highlight and i == 0
        color = "#006c5f" if emphasized else "#305875"
        label(30, y + 7, name, 20, bold=emphasized)
        label(1190, y + 7, f"{estimate:+.5f}   [{lo:+.5f}, {hi:+.5f}]", 21, color, emphasized, "end")
        ET.SubElement(
            doc,
            "path",
            d=f"M{x(lo)} {y}H{x(hi)}M{x(lo)} {y - 7}v14M{x(hi)} {y - 7}v14",
            stroke=color,
            fill="none",
            **{"stroke-width": "3"},
        )
        ET.SubElement(
            doc, "circle", cx=x(estimate), cy=str(y), r="7", fill=color, **{"data-point": str(i)}
        )
    # A separate key avoids colliding axis labels when a very small margin is shown.
    label(28, height - 14, "Solid line   0", 18)
    if margin is not None:
        label(188, height - 14, f"Dashed line   {margin:+.3f}", 18, "#aa4816")
    label(1190, height - 14, f"Horizontal range   {low:+.4f} to {high:+.4f}", 18, anchor="end")
    return ET.tostring(doc, encoding="unicode")


def primary_chart(check):
    """Use the independent bootstrap calculation for the registered contrast."""
    rows = [("Overall", *check["overall"])]
    rows.extend((f"Layer {i}", *vals) for i, vals in enumerate(check["layers"]))
    return plot("Prediction skill   /   neurons minus random rotations", rows, 0.02)
