"""Motion on the original sinusoidal road. The car follows recorded physical positions only."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from locomotion.figures import AMBER, PAPER

from .hold_layout import BG, GRID, LIGHT, OFFSET, PANEL, SIZE, dot, text
from .hold_scene import COLORS


def hill(x):
    """Gym 0.21 road profile. https://github.com/openai/gym/blob/v0.21.0/gym/envs/classic_control/continuous_mountain_car.py#L116-L134"""
    return np.sin(3 * x) * 0.45 + 0.55


def marker(x):
    """Use equal display units for position and altitude. Image y increases downward."""
    return 32 + (x + 1.2) * 242, 291 - hill(x) * 242, np.arctan(-1.35 * np.cos(3 * x))


def states(q, a, t):
    """Terminal poses stay fixed without introducing a fake motor command."""
    return q[min(t, len(q) - 1)], float(a[t, 0]) if t < len(a) else None


@lru_cache(maxsize=1)
def landscape():
    """Decorative silhouettes stay behind the black curve of the actual road."""
    size = (1000, 620)
    canvas = Image.new("RGB", size)
    d = ImageDraw.Draw(canvas)
    for y in range(size[1]):
        p = y / size[1]
        d.line((0, y, 999, y), tuple(round(v) for v in (147 + 108 * p, 207 + 31 * p, 226 - 50 * p)))
    dot(d, 655, 153, 79, "#fff1c6")
    for verts, color in [
        ([(0, 214), (134, 124), (264, 185), (450, 67), (608, 229), (828, 141), (1000, 42)], "#a5c4c6"),
        ([(0, 188), (166, 282), (300, 161), (545, 314), (733, 231), (1000, 320)], "#789fa3"),
        ([(0, 395), (275, 330), (443, 391), (703, 315), (1000, 370)], "#608b8d"),
    ]:
        d.polygon([*verts, (999, 619), (0, 619)], color)
    road = [tuple(2 * v for v in marker(x)[:2]) for x in np.linspace(-1.33, 0.74, 510)]
    d.polygon([*road, (999, 619), (0, 619)], "#365958")
    d.line(road, "#132f3f", width=14, joint="curve")
    d.line(road, "#fff1c6", width=4, joint="curve")
    x, y, _ = marker(0.45)
    d.line((2 * x, 2 * y, 2 * x, 2 * y - 72), BG, 6)
    d.polygon(
        [(2 * x, 2 * y - 72), (2 * x + 46, 2 * y - 57), (2 * x, 2 * y - 42)],
        "#e45f1e",
        outline=BG,
        width=3,
    )
    return canvas


def vehicle(x, color):
    """Rotate the car on the local derivative of the terrain and draw wheels at road level."""
    image = landscape().copy()
    d = ImageDraw.Draw(image)
    cx, cy, a = marker(x)

    def xy(x, y):
        return 2 * (cx + x * np.cos(a) - y * np.sin(a)), 2 * (cy + x * np.sin(a) + y * np.cos(a))

    def body(points, fill):
        d.polygon([xy(*v) for v in points], fill, outline=BG, width=4)

    body(
        [(-24, -9), (-23, -19), (-14, -21), (-8, -31), (7, -31), (16, -21), (25, -18), (25, -9)], color
    )
    body([(-10, -21), (-5, -28), (5, -28), (11, -21)], BG)
    for dx in (-15, 15):
        dot(d, *xy(dx, -7), 15, BG)
        dot(d, *xy(dx, -7), 6, "#dce8df")
    dot(d, *xy(20, -15), 4, "#fff2cd")
    return image.resize((500, 310), Image.Resampling.LANCZOS)


class Race:
    """Compare suffixes at the same decision index, with early finishers held at the flag."""

    def __init__(self, paths, result, rate):
        self.paths = paths
        self.n = max(len(s) for s, a in paths)
        self.canvas = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.canvas)
        i, j = result["illustration"]
        unit = result["candidate"]["unit"]
        text(
            d,
            32,
            32,
            f"MOUNTAINCAR   /   ARS   /   L0 U{unit}   /   START {i:03d}   /   PASS {j + 1}",
            22,
            COLORS[0],
        )
        text(d, 32, 85, "How long does the climb take?", 46)
        text(d, 1568, 32, f"{rate} decisions per second", 22, LIGHT, anchor="rm")
        for x, col, name in zip(
            OFFSET,
            COLORS,
            ("Original policy", "Random direction", f"Unit {unit} held at zero"),
            strict=True,
        ):
            d.rounded_rectangle((x, 141, x + 500, 622), 14, fill=PANEL)
            dot(d, x + 26, 172, 8, col)
            text(d, x + 47, 172, name, 28, col)
            text(d, x + 18, 575, "Push", 22, LIGHT)
            d.line((x + 120, 575, x + 380, 575), GRID, 9)
            d.line((x + 250, 562, x + 250, 588), PAPER, 2)
            text(d, x + 120, 601, "Left", 18, LIGHT, False, "mm")
            text(d, x + 380, 601, "Right", 18, LIGHT, False, "mm")
        d.rounded_rectangle((32, 642, 1009, 922), 15, PANEL)
        text(d, 58, 674, "Position along the road", 24)
        text(d, 982, 674, "Decision after intervention", 20, LIGHT, False, "rm")
        for level in (0.45, 0.0, -0.6, -1.2):
            x, y = self.point(0, level)
            d.line((x, y, 969, y), AMBER if level == 0.45 else GRID, 2)
            text(d, x - 13, y, f"{level:g}", 18, AMBER if level == 0.45 else LIGHT, True, "rm")
        for k in np.rint(np.linspace(0, self.n - 1, 5)).astype(int):
            x, _ = self.point(k, 0)
            text(d, x, 898, str(k), 18, LIGHT, False, "mm")
        d.rounded_rectangle((1028, 642, 1568, 922), 15, PANEL)
        text(d, 1052, 676, "THIS PASS   /   VS. ORIGINAL", 20, COLORS[2])
        text(
            d,
            1052,
            719,
            f"{result['example_delay']:+.0f} decisions to reach the flag",
            30,
            PAPER,
            limit=488,
        )
        d.line((1052, 753, 1543, 753), GRID, 2)
        est = result["delay"]["original"]
        text(d, 1052, 784, f"Mean delay over {result['matched']} matched starts", 24, LIGHT)
        text(d, 1052, 834, f"{est['mean']:+.1f} decisions", 38, COLORS[2])
        text(
            d, 1052, 882, f"95% interval   {est['ci'][0]:+.1f} to {est['ci'][1]:+.1f}", 22, PAPER, False
        )
        text(
            d,
            32,
            942,
            "Same starting state and hill    ·    Random direction uses the signed change at each step    ·    Finished cars stay at the flag",
            20,
            LIGHT,
            False,
        )
        text(d, 1568, 942, "RECORDED POSITIONS", 18, LIGHT, True, "rm")

    def point(self, i, p):
        return 119 + 850 * i / (self.n - 1), 875 - (p + 1.2) * 94

    def frame(self, t):
        """Draw the current position, upcoming bounded push, and the complete trajectory so far."""
        canvas = self.canvas.copy()
        d = ImageDraw.Draw(canvas)
        text(d, 1568, 88, f"Decision {t} / {self.n - 1}", 34, PAPER, anchor="rm")
        for x, col, (q, a) in zip(OFFSET, COLORS, self.paths, strict=True):
            (pos, vel), cmd = states(q, a, t)
            canvas.paste(vehicle(pos, col), (x, 204))
            if cmd is not None:
                text(d, x + 18, 537, f"Position {pos:+.3f}", 22)
                text(d, x + 480, 537, f"Velocity {vel:+.3f}", 22, LIGHT, False, "rm")
                d.line((x + 250, 575, x + 250 + 130 * cmd, 575), fill=col, width=9)
                text(d, x + 481, 575, f"{cmd:+.2f}", 22, col, anchor="rm")
            else:
                text(d, x + 18, 537, f"Arrived after {len(a)} decisions", 24, col)
                text(d, x + 481, 575, "Off", 20, LIGHT, anchor="rm")
            p = [self.point(k, v) for k, v in enumerate(q[: t + 1, 0])]
            if len(p) > 1:
                d.line(p, col, width=4, joint="curve")
            dot(d, *p[-1], 6, col, BG, 2)
        return canvas
