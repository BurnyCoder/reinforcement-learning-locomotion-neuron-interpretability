"""Show all paired changes and the actual filmed start. Never trim a large rotation."""

from math import ceil, floor

from .holds import heading, unit


def scatter(study):
    """Use one vertical scale per outcome with a separate angle range in each column."""
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="792" viewBox="0 0 1020 792">',
        "<title>Paired motion effects by initial target direction</title>",
        '<rect width="100%" height="100%" fill="#f6f9f7"/>',
        '<g font-family="Arial, sans-serif" font-size="21" fill="#102f35">',
    ]
    for k, title in enumerate(["Narrow sector", "Full circle"]):
        out.append(
            f'<text x="{103 + k * 501}" y="35" font-weight="bold">{title}   /   goal angle</text>'
        )
    for j, (clip, row) in enumerate(zip(study["movies"], study["replicate"]["outcomes"], strict=True)):
        c = row["candidate"]
        top = 99 + j * 242
        label = "degrees" if j == 1 else "simulator units"
        out.append(
            f'<text x="34" y="{top - 24}" font-weight="bold">{unit(c)} · {heading(c)} ({label})</text>'
        )
        vals = [a[j + 1] for table in study["effects"].values() for a in table]
        low, high = floor(min(0, *vals)), ceil(max(0, *vals))
        ratio = 143 / max(high - low, 1)
        for k, key in enumerate(("replicate", "bearings")):
            left = 102 + 501 * k
            limit = 180 if k else 15
            color = "#6552a5" if k else "#007464"
            for tick in (low, 0, high):
                y = top + (high - tick) * ratio
                stroke = "#557477" if tick == 0 else "#ccd8d4"
                out.append(f'<path d="M {left} {y:.2f} h 374" stroke="{stroke}" stroke-width="2"/>')
                if tick == 0 or abs(tick) * ratio >= 21:
                    out.append(f'<text x="{left - 10}" y="{y + 7:.2f}" text-anchor="end">{tick}</text>')
            for v in (-limit, 0, limit):
                x = left + 187 * (1 + v / limit)
                out.append(f'<text x="{x:.1f}" y="{top + 173}" text-anchor="middle">{v}°</text>')
            marker = []
            for idx, a in enumerate(study["effects"][key]):
                x = left + 187 * (1 + a[0] / limit)
                y = top + (high - a[j + 1]) * ratio
                pick = k == 0 and idx == clip["start"]
                mark = (
                    'r="7.5" stroke="#102f35" stroke-width="2" fill="#ffc15d" data-example="yes"'
                    if pick
                    else f'r="4.3" fill="{color}" fill-opacity=".7"'
                )
                (marker if pick else out).append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" data-start="{idx}" {mark}/>'
                )
            out.extend(marker)
    return "\n".join([*out, "</g></svg>"])
