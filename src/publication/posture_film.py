"""Plot measured body trajectories alongside the three synchronized MuJoCo replays.

Time traces show natural coordinates. Effect estimates use the independently
specified comparison directions. In particular a positive crouch is a lower z.
"""

import numpy as np
from PIL import Image, ImageDraw

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from posture.geometry import DISTAL, signals
from sustained.design import HOLD, WARM

from .hold_layout import ARMS, BG, GRID, LIGHT, OFFSET, PANEL, PAPER, SIZE, Layout, dot, text
from .hold_scene import COLORS, W
from .holds import unit
from .posture import label

VIEW = {
    "left": -56,
    "foot": -23,
    "crouch": -16,
    "lean": -24,
    "spring": -17,
    "hip": -71,
    "inversion": -26,
}
TITLES = {
    "left": "Leftward travel",
    "foot": "Lifting one foot",
    "crouch": "A lower stance",
    "lean": "Leaning the torso",
    "spring": "Clearance above the floor",
    "hip": "A change of hip angle",
    "inversion": "Test for tipping",
}
GOLD = "#FFDC6A"


def annotated_value(value, c):
    """Distinguish arm fractions from differences in percentage points."""
    if c["name"] == "inversion":
        s = f"{100 * value:+.1f} pp"
    elif c["name"] in ("hip", "lean"):
        s = f"{value:+.1f}°"
    else:
        s = f"{value:+.3f}"
    return s.replace("-", "−")


def measurements(q, axis, c):
    """Use a physical ordinate throughout the real trajectory, including the recovery period."""
    x = signals(q, axis)[:, c["feature"]]
    if c["name"] == "left":
        return x - x[WARM]
    return -x if c["name"] == "crouch" else x


def interval(sets):
    """Give all three traces one zero-inclusive vertical scale with breathing room."""
    lo, hi = min(0, min(s.min() for s in sets)), max(0, max(s.max() for s in sets))
    margin = 0.09 * max(hi - lo, 0.1)
    return lo - margin, hi + margin


def caption(c):
    """Name the raw vertical axis independently of the signed aggregate."""
    key = c["name"]
    return {
        "left": "Travel left of the goal line",
        "foot": f"Foot {c['feature']} clearance",
        "hip": f"Hip {c['feature'] - 8} angle in degrees",
        "crouch": "Torso height",
        "lean": f"Elevation of body {'X' if c['feature'] == 6 else 'Y'} in degrees",
        "spring": "Lowest point above the floor",
        "inversion": "Inverted (1) or upright (0)",
    }[key]


def overlay(c):
    """Place a gold marker at the exact distal endpoint or hip in every view."""
    import mujoco as mj

    def mark(scene, model, data):
        if c["name"] == "foot":
            g = model.geom(DISTAL[c["feature"] - 1]).id
            pos = 2 * data.geom_xpos[g] - data.xpos[model.geom_bodyid[g]]
        elif c["name"] == "hip":
            pos = data.xanchor[model.joint("hip_" + str(c["feature"] - 8)).id]
        else:
            return
        marker = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            marker,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.099),
            pos,
            np.eye(3).ravel(),
            np.array([1.0, 0.83, 0.08, 1.0], np.float32),
        )
        scene.ngeom += 1
        return pos.copy()

    return mark


def validate_clips(root, test):
    """Bind the example choice, SHA-256, frame count and physical duration to the frozen report."""
    source = read(root / "movies.json")
    if source["source"] != fingerprint(root / "replicate/summary.json") or len(source["clips"]) != 7:
        raise ValueError("Stale posture film collection")
    for clip, r in zip(source["clips"], test["outcomes"], strict=True):
        p = root / "replicate" / f"{r['example']:03d}.npz"
        c = r["candidate"]
        name = "ant-" + c["name"]
        if not (
            clip["index"] == c["index"]
            and clip["start"] == r["example"]
            and clip["name"] == name
            and clip["path"] == "results/ant-posture/replicate/" + p.name
            and fingerprint(p) == clip["digest"]
            and clip["poses"] == 1 + max(clip["decisions"])
            and clip["frames"] == clip["poses"] * 2
            and abs(clip["effect"] - r["example_shift"]) < 1e-10
            and clip["still"] == WARM + HOLD
        ):
            raise ValueError("Posture film does not match the illustration rule")
        for ext in (".mp4", ".gif", ".png"):
            if fingerprint(root.parent.parent / "docs" / (name + ext)) != clip["sha256"][name + ext]:
                raise ValueError("Posture movie digest mismatch")
    return source["clips"]


class Motion(Layout):
    """Reuse the original film clock. Trace each arm until its own first arrival."""

    def __init__(self, data, result, count, dt):
        self.dt = dt
        self.q, self.hit, self.goal = data["state"], data["arrived"], data["goal"]
        self.size = max(map(len, self.q))
        self.c = c = result["candidate"]
        key = c["name"]
        self.traces = [measurements(q, data["axis"], c) for q in self.q]
        self.image = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.image)
        text(
            d,
            32,
            31,
            f"GOALREACHANT    /    {unit(c)}    /    START {result['example']:03d}",
            22,
            COLORS[0],
        )
        text(d, 32, 83, TITLES[key], 46, limit=657)
        text(d, 896, 35, f"Hold  {WARM * dt:.2f}–{(WARM + HOLD) * dt:.2f} s", 24, COLORS[2])
        text(d, 1568, 35, "½ speed", 24, LIGHT, anchor="rm")
        warning = (
            "2× MAX  ·  ABOVE RANGE"
            if c["above"]
            else "ZERO  ·  BELOW RANGE"
            if c["below"]
            else c["level"].upper() + "  ·  IN RANGE"
        )
        text(d, 837, 83, warning, 19, GOLD if c["above"] or c["below"] else LIGHT, True, "rm", 242)
        for arm, (x, col) in enumerate(zip(OFFSET, COLORS, strict=True)):
            d.rounded_rectangle((x, 143, x + W, 611), 14, fill=PANEL)
            dot(d, x + 26, 172, 8, col)
            text(d, x + 46, 172, ARMS[arm], 28, col)
        text(d, OFFSET[1] + W - 16, 172, "draw 1", 20, LIGHT, False, "rm")
        text(d, OFFSET[2] + W - 16, 172, f"hold at {c['value']:.3f}", 22, COLORS[2], True, "rm")
        d.rounded_rectangle((32, 633, 1016, 918), 16, fill=PANEL)
        d.rounded_rectangle((1036, 633, 1568, 918), 16, fill=PANEL)
        text(d, 56, 665, caption(c), 26, limit=554)
        annotation = (
            "Ring tracks the leg even if hidden" if key in ("hip", "foot") else "Shading marks the hold"
        )
        text(d, 986, 665, annotation, 20, GOLD if key in ("hip", "foot") else LIGHT, False, "rm")
        # No interpolation of physics. Lines join consecutive recorded measurements.
        a, b = 140, 969
        top, bottom = 707, 861
        # A flat zero in a binary trace means none of the three bodies tipped.
        lo, hi = (-0.06, 1.06) if key == "inversion" else interval(self.traces)

        def x(i):
            return a + (b - a) * i / (self.size - 1)

        def y(v):
            return bottom - (bottom - top) * (v - lo) / (hi - lo)

        self.x = x
        self.curves = [[(x(k), y(v)) for k, v in enumerate(trace)] for trace in self.traces]
        d.rectangle((x(WARM), top, x(WARM + HOLD), bottom), fill="#3A4140")
        for t in (WARM, WARM + HOLD):
            d.line((x(t), top, x(t), bottom), COLORS[2], 2)
        bounds = (1, 0) if key == "inversion" else (hi, lo)
        for v in sorted({*bounds, 0}):
            d.line((a, y(v), b, y(v)), LIGHT if v == 0 else GRID, 1)
        for v in bounds:
            text(d, a - 13, y(v), f"{v:.2f}", 20, LIGHT, False, "rm", 86)
        for i in (0, (self.size - 1) // 2, self.size - 1):
            text(d, x(i), 890, f"{dt * i:.2f} s", 20, LIGHT, False, "mm")
        sign = "+" if c["sign"] > 0 else "−"
        note = {
            "hip": sign + " angle",
            "lean": sign + " elevation",
            "inversion": "fraction (pp)",
            "foot": "mean rise",
            "crouch": "mean drop",
            "spring": "peak rise",
            "left": "at release",
        }[key]
        text(d, 1061, 662, label(c) + "   /   " + note, 24, LIGHT, limit=480)
        text(d, 1061, 710, annotated_value(result["example_shift"], c), 36, COLORS[2])
        text(d, 1544, 710, "This trial", 21, LIGHT, False, "rm")
        d.line((1060, 751, 1545, 751), GRID, 2)
        effect = result["tests"][0]
        text(d, 1061, 781, f"{count} starts   /   ±15° sector", 23)
        text(
            d,
            1543,
            781,
            "Passed" if result["passed"] else "Did not pass",
            21,
            COLORS[0] if result["passed"] else GOLD,
            True,
            "rm",
        )
        text(d, 1061, 824, "Mean   " + annotated_value(effect["mean"], c), 28, COLORS[2])
        bounds = " to ".join(annotated_value(v, c) for v in effect["ci"])
        text(d, 1061, 872, "95% interval   " + bounds, 21, LIGHT, False, limit=480)
        text(
            d,
            32,
            940,
            "Goal direction → at reset     ·     Gold arrow follows the torso     ·     Arrivals stay at the last pose",
            20,
            LIGHT,
            False,
            limit=1024,
        )
        # The right-hand label defines the favorable sign for every measure.
        text(d, 1568, 940, "CHANGE IN THE TESTED DIRECTION   /   VS ORIGINAL", 18, LIGHT, True, "rm")

    def frame(self, i, render):
        image = self.image.copy()
        d = ImageDraw.Draw(image)
        self.clock(d, i)
        d.line((self.x(i), 707, self.x(i), 861), PAPER, 2)
        for arm, (x, col, q, curve) in enumerate(zip(OFFSET, COLORS, self.q, self.curves, strict=True)):
            k = min(i, len(q) - 1)
            image.paste(render(q[k], arm, k), (x, 201))
            end = k + 1 == len(q)
            if end:
                desc = "Arrived" if self.hit[arm] else "Window ended"
                note = f"{desc} at {k * self.dt:.2f} s"
            else:
                note = f"{np.linalg.norm(self.goal - q[k, :2]):.2f} units to goal"
            text(d, x + 19, 583, note, 23, col if end else PAPER)
            if arm and WARM <= i < WARM + HOLD and not end:
                text(d, x + W - 18, 583, "EDIT ON", 20, col, anchor="rm")
            if k:
                d.line(curve[: k + 1], fill=col, width=4, joint="curve")
            dot(d, *curve[k], 6, col, BG, 2)
        return image
