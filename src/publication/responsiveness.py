"""Check the shape of the goal controls from the stored coordinates alone.

The discovery time course was requested after seeing the registered endpoint.
See reports/experiments/ant/diagnostics.md for scope and interpretation.
"""

import math

import numpy as np
from PIL import Image

from locomotion.figures import AMBER, INK, MINT, MUTED, PAPER, RULE, RUST, TEAL, Canvas
from locomotion.runtime import read


def projected(record):
    """Check all endpoints, then average the two directions within a reset."""
    goals, paths, actions, arm = (record[k] for k in ("goals", "xy", "action", "arm"))
    reference = arm == "original"
    held = arm == "goal"
    sham = arm == "sham"
    pulse = arm == "whole"
    if reference.sum() != 1 or held.sum() != 1 or not pulse.any() or not sham.any():
        raise ValueError("Missing or repeated control trajectory")
    delta = goals[1] - goals[0]
    axis = np.stack((delta, -delta)) / np.linalg.norm(delta)
    offset = paths - paths[:, reference]
    d = np.einsum("iutk,ik->iut", offset, axis)
    np.testing.assert_allclose(d[:, :, -1], record["d5"], atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(offset[:, :, 0], 0.0)
    np.testing.assert_array_equal(offset[:, sham], 0.0)
    expected = np.broadcast_to(actions[:, held], actions[:, pulse].shape)
    np.testing.assert_allclose(actions[:, pulse], expected, atol=1e-6, rtol=0)
    return np.stack([d[:, mask].mean(axis=(0, 1)) for mask in (pulse, held)])


def summarize(pairs):
    """Preserve the pairing in the contrast as well as both mean curves."""
    n = len(pairs)
    rng = np.random.default_rng([20261229, 305])
    resampled = rng.multinomial(n, np.full(n, 1 / n), size=10_000) / n
    result = {"starts": n}
    first, second = pairs[:, 0], pairs[:, 1]
    for key, y in (("pulse", first), ("held", second), ("held_minus_pulse", second - first)):
        lo, hi = np.quantile(resampled @ y, [0.025, 0.975], axis=0)
        result[key] = {"mean": y.mean(axis=0).tolist(), "low": lo.tolist(), "high": hi.tolist()}
    return result


def read_curves(root):
    """Skip incomplete phases. Never inspect a partial intervention outcome."""
    curves = {}
    for phase in ("discovery", "test"):
        folder = root / "steering" / phase
        if not (folder / "summary.json").exists():
            continue
        summary = read(folder / "summary.json")
        if not summary["complete"]:
            continue
        rows = []
        for i in range(summary["starts"]):
            with np.load(folder / f"start_{i:03d}.npz", allow_pickle=False) as record:
                if int(record["index"]) != i or str(record["signature"]) != summary["signature"]:
                    raise ValueError("Mixed trajectory versions")
                rows.append(projected(record))
        curves[phase] = summarize(np.stack(rows))
        for key, source in (("pulse", "whole_layer_d5"), ("held", "whole_goal_d5")):
            np.testing.assert_allclose(
                curves[phase][key]["mean"][-1], summary[source], rtol=0.0, atol=1e-12
            )
    return curves


def describe(phase, values):
    """Keep the difference of responses separate from individual neuron effects."""
    gap = values["held_minus_pulse"]
    title = "Discovery" if phase == "discovery" else "Steering test"
    return (
        f"{title} control diagnostic across {values['starts']} paired starts. After five decisions "
        f"the sustained goal change minus the one-action pulse was {gap['mean'][-1]:+.6f} simulator "
        f"units (pointwise paired 95% interval {gap['low'][-1]:+.6f} to {gap['high'][-1]:+.6f}). "
        "The discovery endpoint was known when this time course was added. The original "
        "five-decision test and candidate set are unchanged."
    )


def draw(folder, phase, stats):
    """Use one zero-centered scale for all conditions with pointwise whiskers."""
    c = Canvas()
    label = "DISCOVERY" if phase == "discovery" else "STEERING TEST"
    c.box(0, 0, 1600, 150, INK)
    c.text(64, 39, "GOALREACHANT    /    RESPONSE TO A CHANGE IN TARGET", 21, MINT, True)
    c.text(64, 99, "What changes in the first five decisions?", 48, PAPER, True, width=1090)
    c.text(1534, 44, label, 21, AMBER, True, "rm")
    c.text(1534, 100, f"{stats['starts']} paired starts", 30, PAPER, True, "rm")
    c.text(64, 203, "Mean displacement toward the alternative goal", 31, INK, True)
    c.text(
        64,
        248,
        "Simulator distance from the unmodified path, projected onto the line between goals",
        23,
        MUTED,
    )
    c.box(60, 292, 990, 474, "white")
    center = 530
    peak = max(
        abs(y) for arm in ("held", "pulse") for k in ("low", "high", "mean") for y in stats[arm][k]
    )
    order = 10 ** math.floor(math.log10(max(peak / 3, 1e-8)))
    tick = next(i * order for i in (1, 2, 2.5, 5, 10) if 3 * i * order >= peak)

    def to_y(v):
        return center - 66 * v / tick

    for i in range(-3, 4):
        y = to_y(i * tick)
        c.line([(192, y), (1010, y)], RULE if i else INK, 1 if i else 2)
        c.text(174, y, f"{i * tick:+.4f}" if i else "0", 20, MUTED, False, "rm")
    for j in range(6):
        c.text(245 + 142 * j, 792, str(j), 22, INK, True, "mm")
    c.text(596, 836, "Decision after the change", 21, MUTED, True, "mm")
    for index, (arm, title, color) in enumerate(
        (("pulse", "One-action pulse", TEAL), ("held", "Keep the new goal", RUST))
    ):
        result = stats[arm]
        points = []
        for j, value in enumerate(result["mean"]):
            x = 245 + 142 * j + (index * 2 - 1) * 9
            y0, y1 = to_y(result["low"][j]), to_y(result["high"][j])
            c.line([(x, y0), (x, y1)], color, 2)
            for y in [y0, y1]:
                c.line([(x - 7, y), (x + 7, y)], color, 2)
            points.append((x, to_y(value)))
        c.line(points, color, 4)
        for x, y in points:
            c.dot(x, y, 7, color)
        y = 311 + index * 151
        c.text(1100, y, title, 26, color, True)
        c.text(1100, y + 54, f"{result['mean'][-1]:+.6f}", 43, INK, True)
        c.text(1100, y + 99, "Mean at decision five", 21, MUTED)
    lines = (
        "Both receive the same first action.",
        "The pulse then returns to the original",
        "goal. The other run keeps following",
        "the alternative goal.",
    )
    for i, line in enumerate(lines):
        c.text(1100, 632 + 32 * i, line, 21, INK, width=435)
    c.text(1100, 797, "Whiskers show pointwise 95% intervals.", 19, MUTED, width=436)
    c.text(1100, 831, "Exploratory time course · paired bootstrap", 19, MUTED, width=436)
    temp = folder / f"goal-response-{phase}.tmp"
    c.image.crop((0, 0, 3200, 1800)).resize((1600, 900), Image.Resampling.LANCZOS).save(
        temp, format="PNG"
    )
    temp.replace(temp.with_suffix(".png"))
