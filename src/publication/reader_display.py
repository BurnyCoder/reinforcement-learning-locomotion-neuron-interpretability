"""Display raw blinded comparisons only after the independent full-panel audit.

See reports/experiments/ant/reader-display.md. Request identity and pair
content are confounded. This plot cannot establish an effect of position.
"""

from xml.etree import ElementTree as ET

import numpy as np

from locomotion.runtime import read


def assignment_limits(labels, choices, widths, batch=None):
    """Reconstruct the signed contrast and an upper bound independent of answers.

    The valid fraction cancels across an entire permutation. See the derivation
    in reports/experiments/ant/reader-display.md. Never use this for selection.
    """
    if labels.shape != choices.shape or len(choices) != 2 * sum(widths):
        raise ValueError("Missing or repeated targets")
    draws = np.random.default_rng([20261229, 2002, 5, 0])
    means = np.zeros_like(choices, dtype=float)
    start = 0
    for width in [*widths, *widths]:
        group = slice(start, start + width)
        bank = np.stack([draws.permutation(width) for _ in range(100)])
        means[group] = choices[group][bank].mean(0)
        start += width
    deltas = (choices - means) / 2
    result = {}
    for key, ids in zip(("native", "rotated"), np.split(np.arange(len(choices)), 2), strict=True):
        bound = np.mean(abs(deltas[ids]))
        gain = np.mean(labels[ids] * deltas[ids])
        if abs(gain) > bound + 1e-12:
            raise ValueError("Gain exceeds the maximum permitted by the reader outputs")
        result[key] = {"gain": float(gain), "bound": float(bound)}
        if batch is not None:
            # A generated array can make choices dependent even on disjoint resets.
            groups = np.arange(choices.shape[1]) // batch
            scores = (labels[ids] * deltas[ids]).mean(0)
            if groups[-1] < 1:
                raise ValueError("Omission needs multiple reader batches")
            result[key]["omit_request"] = [float(scores[groups != g].mean()) for g in np.unique(groups)]
    return result


def pack(values, labels, choices, absent):
    """Match the two hidden values to their archived winner before serialization."""
    if values.ndim != 3 or values.shape[2] != 2 or not values.size or values.shape[0] % 2:
        raise ValueError("Expected both panels, with two values per comparison")
    n, m, _ = values.shape
    if labels.shape != (n, m) or choices.shape != (n, m) or absent.shape != (m,):
        raise ValueError("Pair order or panel size changed")
    if not np.isfinite(values).all() or not all(
        np.isin(a, (-1, 0, 1)).all() for a in (choices, absent)
    ):
        raise ValueError("Unexpected value or answer")
    a, b = values[:, :, 0], values[:, :, 1]
    if not np.array_equal((a > b).astype(int) - (b > a).astype(int), labels):
        raise ValueError("Archive labels differ from the displayed comparisons")

    def letters(row, other="?"):
        return "".join({-1: "B", 0: other, 1: "A"}[v] for v in row)

    points = np.where(choices == 0, 0.0, np.where(labels == 0, 0.5, choices == labels))
    result = {
        "absent": letters(absent),
        "answers": [letters(x) for x in choices],
        "key": [letters(x, "T") for x in labels],
        "values": values.tolist(),
        "accuracy": points.mean(axis=1).tolist(),
    }
    for key, ids in zip(("native", "rotated"), np.split(np.arange(n), 2), strict=True):
        result[key] = {
            "actual": ((labels[ids] + 1) / 2).mean(axis=0).tolist(),
            "reader": (choices[ids] == 1).mean(axis=0).tolist(),
        }
    return result


def display(root, records, inventory):
    """Link the paired data to the discovery explanations and the graded targets."""
    from locomotion.ant import OBS_NAMES
    from locomotion.rules import language_data

    from .blind import _rows_and_labels

    folder = root / "language/judge"
    inputs = read(folder / "inputs.json")
    obs, values, starts = language_data(root, "test")
    rows, labels = _rows_and_labels(values, starts, inputs)
    np.testing.assert_array_equal(labels, read(folder / "truth.json")["labels"])
    answers = []
    for i, record in enumerate(records):
        choice = read(folder / f"{i:04d}/choices.json")
        if choice["target"] != i or record["target"] != i or not record["complete"]:
            raise ValueError("Missing or reordered target")
        answers.append(choice["choices"])
    panel = pack(
        values[rows].transpose(2, 0, 1),
        labels,
        np.array(answers),
        np.array(read(folder / "absent.json")["choices"]),
    )
    np.testing.assert_array_equal(panel["accuracy"], [r["accuracy"] for r in records])
    panel["limits"] = assignment_limits(
        labels, np.asarray(answers), [256] * 4, inputs["reader"]["batch_pairs"]
    )
    estimates = read(folder.parent / "summary.json")
    for key, value in panel["limits"].items():
        np.testing.assert_allclose(value["gain"], estimates[key]["gain"], rtol=0, atol=1e-12)
    entries = read(folder.parent / "frozen.json")["entries"]
    for i, entry in enumerate(entries):
        if entry["target"] != i or (
            i < len(inventory) and entry["description"] != inventory[i].get("description", "")
        ):
            raise ValueError("Incorrect explanation attached to target")
    # Use the actual five-decimal input strings, including signed zeros.
    return {
        **panel,
        "batch": inputs["reader"]["batch_pairs"],
        "starts": inputs["starts"],
        "fields": list(OBS_NAMES),
        "obs": [[[f"{x:.5f}" for x in side] for side in pair] for pair in obs[rows]],
        "rotated_text": [e["description"] for e in entries[len(inventory) :]],
        "placeholder": [u["std"] == 0 for u in inventory],
    }


def pattern_chart(panel):
    """Show answer frequency and true response ordering on the same full scale."""
    n = len(panel["absent"])
    ink, teal, clay = "#112f35", "#007564", "#ab4212"
    title = "Which side did the reader choose?"
    doc = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": "1216",
            "height": "490",
            "viewBox": "0 0 1216 490",
            "role": "img",
            "aria-labelledby": "heading",
        },
    )
    ET.SubElement(doc, "title", id="heading").text = title
    ET.SubElement(doc, "rect", width="1216", height="490", rx="14", fill="#f3f6f4")

    def label(x, y, value, size=20, color=ink, weight=400, anchor="middle"):
        ET.SubElement(
            doc,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-family": "Arial, sans-serif",
                "text-anchor": anchor,
                "font-weight": str(weight),
            },
        ).text = value

    label(26, 38, title, 26, weight=700, anchor="start")
    label(688, 38, "Filled bar   /   chose A", 21, teal, 700)
    label(998, 38, "Orange line   /   A higher", 21, clay, 700)
    left, span = 195, 994
    stride = span / n
    for level, (key, name) in enumerate((("native", "Neurons"), ("rotated", "Rotation"))):
        top = 76 + level * 169
        bottom = top + 120
        label(22, top + 66, name, 21, weight=700, anchor="start")
        for score in (0, 0.5, 1.0):
            y = bottom - score * 120
            label(left - 11, y + 7, f"{score:.0%}", 17, anchor="end")
            ET.SubElement(doc, "path", d=f"M{left} {y}h{span}", stroke="#a6bcb9", fill="none")
        for j, (reader, truth) in enumerate(
            zip(panel[key]["reader"], panel[key]["actual"], strict=True)
        ):
            x = left + (j + 0.5) * stride
            y = bottom - 120 * reader
            ET.SubElement(
                doc,
                "rect",
                x=str(x - 8),
                y=str(y),
                width="16",
                height=str(120 * reader),
                fill=teal,
                **{"data-response": str(reader)},
            )
            ET.SubElement(
                doc,
                "path",
                d=f"M{x - 11} {bottom - 120 * truth}h22",
                stroke=clay,
                fill="none",
                **{"stroke-width": "4"},
            )
    label(22, 411, "No description", 19, anchor="start")
    label(22, 454, "Pair", 19, weight=700, anchor="start")
    for j, answer in enumerate(panel["absent"]):
        x = left + (j + 0.5) * stride
        if j and j % panel["batch"] == 0:
            ET.SubElement(
                doc,
                "path",
                d=f"M{x - stride / 2} 57v402",
                stroke="#789392",
                fill="none",
                **{"stroke-dasharray": "6 6", "stroke-width": "2"},
            )
        label(x, 411, answer, 20, weight=700)
        label(x, 454, str(j + 1), 17)
    return ET.tostring(doc, encoding="unicode") + "\n"
