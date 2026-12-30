"""Link every measured point to its own recorded Ant comparison.

The two retrospective examples illustrate sign reversal and a trajectory
moving against the average. Keep the two physical scales separate.
"""

from xml.etree import ElementTree as ET

import numpy as np

from .hold_gallery import SITE
from .holds import unit


def paired(clip):
    """Use physical gaps for the same pairs as in the table, preserving reset numbers."""
    pairs = np.asarray(clip["release"]["replicate"], dtype=float)
    gaps = pairs[:, -1] - pairs[:, 0]
    starts = np.flatnonzero(np.isfinite(gaps).all(axis=1))
    summary = clip["release"]["summary"]
    if len(starts) != summary["n"] or clip["start"] not in starts:
        raise ValueError("Incomplete release scatter")
    a, b = gaps[starts].T
    np.testing.assert_allclose([a.mean(), b.mean()], summary["gap"], atol=1e-12, rtol=0)
    inside = (a < 0) & (b > 0) if clip["name"] == "ant-hip" else b > a
    return {int(i): (x, y, keep) for i, x, y, keep in zip(starts, a, b, inside, strict=True)}


def figure(rows):
    """Square axes within each panel. The gold point is painted last and never jittered."""
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1080 626", width="1080", height="626"
    )
    ET.SubElement(root, "title").text = "Orange minus teal at release and a quarter-second later"
    ET.SubElement(root, "rect", width="1080", height="626", fill="#f8faf7")
    page = ET.SubElement(
        root, "g", attrib={"font-family": "Arial, sans-serif", "fill": "#12323a", "font-size": "18"}
    )

    def text(x, y, value, **attrs):
        el = ET.SubElement(page, "text", x=str(x), y=str(y), attrib={"text-anchor": "middle", **attrs})
        el.text = value

    text(540, 33, "Orange minus teal at two moments", **{"font-size": "26", "font-weight": "bold"})
    text(
        540,
        61,
        "Each dot is one start. Gold marks the film. The dashed line marks no change in the gap.",
    )
    for key, x0, lo, hi, ticks in [
        ("hip", 99, -70, 70, range(-60, 61, 30)),
        ("left", 639, -1, 5, range(-1, 6)),
    ]:
        row = next(r for r in rows if r["name"] == key)
        clip = row["clip"]
        data = paired(clip)
        hip = key == "hip"
        title = "Hip 1 angle (degrees)" if hip else "Leftward travel (units)"
        text(
            x0 + 192,
            102,
            unit(row["candidate"]) + "  ·  " + title,
            **{"font-size": "22", "font-weight": "bold"},
        )
        count = sum(int(p[2]) for p in data.values())
        verdict = "went from below to above teal" if hip else "gained leftward ground on teal"
        text(x0 + 192, 130, f"{count} of {len(data)} {verdict}", fill="#006454")
        top, side = 154, 384
        bottom, right = top + side, x0 + side

        def scale(v, lo=lo, hi=hi, side=side):
            if not lo <= v <= hi:
                raise ValueError("Scatter coordinate would be clipped")
            return side * (v - lo) / (hi - lo)

        ET.SubElement(
            page,
            "rect",
            x=str(x0),
            y=str(top),
            width=str(side),
            height=str(side),
            fill="#ffffff",
            stroke="#9eafae",
        )
        if hip:
            ET.SubElement(
                page,
                "rect",
                x=str(x0),
                y=str(top),
                width=str(side // 2),
                height=str(side // 2),
                fill="#d3eee3",
            )
        else:
            ET.SubElement(
                page, "polygon", points=f"{x0},{top} {right},{top} {x0},{bottom}", fill="#d3eee3"
            )
        for tick in ticks:
            x, y = x0 + scale(tick), bottom - scale(tick)
            line = "#789792" if tick == 0 else "#cfdad8"
            ET.SubElement(
                page, "path", d=f"M{x0} {y}H{right} M{x} {top}V{bottom}", stroke=line, fill="none"
            )
            text(x, bottom + 26, str(tick).replace("-", "−"))
            text(x0 - 14, y + 6, str(tick).replace("-", "−"), **{"text-anchor": "end"})
        ET.SubElement(
            page,
            "path",
            d=f"M{x0} {bottom} L{right} {top}",
            stroke="#4a6467",
            fill="none",
            attrib={"stroke-dasharray": "7 5", "stroke-width": "2"},
        )
        text(x0 + side / 2, 602, "Gap at release", **{"font-weight": "bold"})
        text(
            0,
            0,
            "Gap 0.25 s later",
            transform=f"translate({x0 - 67} {top + side / 2}) rotate(-90)",
            **{"font-weight": "bold"},
        )
        # Standalone SVG anchors work without scripts. An embedded GitHub image stays static.
        # https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Element/a
        for i in sorted(data, key=lambda j: j == clip["start"]):
            a, b, inside = data[i]
            film = i == clip["start"]
            label = f"Start {i:03d} · {a:+.3f} to {b:+.3f}" + (" · filmed" if film else "")
            target = f"{SITE}replay.html?clip={clip['name']}&set=replicate&start={i}"
            link = ET.SubElement(page, "a", href=target, attrib={"aria-label": title + " · " + label})
            ET.SubElement(link, "title").text = label
            ET.SubElement(
                link,
                "circle",
                cx=f"{x0 + scale(a):.3f}",
                cy=f"{bottom - scale(b):.3f}",
                r="8" if film else "4.5",
                fill="#ffca48" if film else "#006b61" if inside else "#536782",
                opacity="1" if film else "0.68",
                stroke="#173540" if film else "#ffffff",
                attrib={"stroke-width": "2.8" if film else "0.65"},
            )
    return ET.tostring(root, encoding="unicode")


def description():
    """State the different shaded conditions so readers do not infer a shared rule."""
    return (
        "The green area on the left marks starts where the orange hip angle went from smaller than teal’s to larger. "
        "On the right it marks an increase in orange’s leftward position relative to teal. "
        "The filmed hip is inside the shaded region. The filmed leftward shift is outside it. "
        "We chose these two contrasts after inspecting the recordings."
    )
