"""Compose three synchronized camera views, one fixed map and two separate estimates."""

import numpy as np
from PIL import Image, ImageDraw

from locomotion.ant import GOAL_THRESHOLD
from locomotion.figures import AMBER, PAPER, _font
from sustained.design import HOLD, WARM

from .hold_movie import point_map, series, status
from .hold_scene import COLORS, W
from .holds import heading, unit

SIZE = (1600, 960)
BG, PANEL, GRID, LIGHT = "#0D232C", "#193640", "#33535D", "#B6CBD0"
OFFSET = (32, 550, 1068)
RESULTS = ("right of original", "extra torso rotation", "less forward travel")
ARMS = ("Original policy", "Random direction", "Single neuron")


def text(d, x, y, s, size=22, color=PAPER, bold=True, anchor="lm", limit=None):
    """Align values by their baselines and fit text on fallback fonts."""
    while limit and d.textlength(s, font=_font(size // 2, bold)) > limit and size > 14:
        size -= 2
    d.text((x, y), s, font=_font(size // 2, bold), fill=color, anchor=anchor)


def dot(d, x, y, r, fill, outline=None, w=2):
    d.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=w)


def value(v, j):
    return f"{v:+.1f}°" if j == 1 else f"{v:+.2f} units"


class Layout:
    """Precompute equal scales and fixed marks from the complete recording, then reveal only elapsed motion."""

    def __init__(self, data, result, j, count, dt):
        self.j = j
        self.dt = dt
        self.result = result
        self.c = c = result["candidate"]
        self.q, self.hit, self.goal = data["state"], data["arrived"], data["goal"]
        self.size = max(map(len, self.q))
        self.series = [series(q, data["axis"])[:, j] for q in self.q]
        # Include the target in the returned coordinates for an exact map marker.
        paths = [q[:, :2] for q in self.q] + [np.atleast_2d(self.goal)]
        self.paths, scale = point_map(paths, self.goal, data["axis"], (85, 713, 946, 873))
        self.image = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.image)
        text(
            d,
            32,
            32,
            f"GOALREACHANT    /    {unit(c).upper()}    /    START {result['illustration']:03d}",
            22,
            COLORS[0],
        )
        text(d, 32, 87, heading(c), 50, limit=806)
        text(d, 896, 35, f"Hold  {WARM * dt:.2f}–{(WARM + HOLD) * dt:.2f} s", 24, COLORS[2])
        text(d, 1568, 35, "½ speed", 24, LIGHT, anchor="rm")
        for arm, (x, col) in enumerate(zip(OFFSET, COLORS)):
            d.rounded_rectangle((x, 143, x + W, 611), 14, fill=PANEL)
            dot(d, x + 26, 172, 8, col)
            text(d, x + 46, 172, ARMS[arm], 28, col)
        text(d, OFFSET[1] + W - 16, 172, "draw 1", 20, LIGHT, False, "rm")
        text(d, OFFSET[2] + W - 16, 172, f"hold at {c['value']:.3f}", 22, COLORS[2], True, "rm")
        d.rounded_rectangle((32, 633, 1020, 923), 16, fill=PANEL)
        text(d, 58, 665, "Paths from above", 26)
        text(d, 997, 665, "Toward goal  →", 22, AMBER, True, "rm")
        x0, y0 = self.paths[0][0]
        for jx in range(-1, int(945 / scale) + 2):
            x = x0 + jx * scale
            if 55 <= x <= 998:
                d.line((x, 697, x, 885), GRID, 1)
        for jy in range(-int(190 / scale) - 1, int(190 / scale) + 2):
            y = y0 + jy * scale
            if 696 <= y <= 885:
                d.line((55, y, 998, y), GRID, 1)
        xg, yg = self.paths[-1][0]
        d.line((x0, y0, xg, yg), fill="#607F88", width=2)
        dot(d, xg, yg, scale * GOAL_THRESHOLD, None, AMBER, 4)
        d.rectangle((x0 - 7, y0 - 7, x0 + 7, y0 + 7), outline=PAPER, width=3)
        text(d, 58, 900, "Gold arrow = torso orientation", 20, LIGHT, False)
        text(d, 981 - scale - 12, 900, "1 unit", 20, PAPER, False, "rm")
        d.line((981 - scale, 900, 981, 900), PAPER, 3)
        for x in (981 - scale, 981):
            d.line((x, 894, x, 906), PAPER, 3)
        d.rounded_rectangle((1038, 633, 1568, 923), 16, fill=PANEL)
        text(d, 1064, 664, "THIS START   /   VS. ORIGINAL", 20, COLORS[2])
        d.line((1064, 777, 1542, 777), GRID, 2)
        effect = result["contrasts"]["original"]
        stamp = "Passed" if result["passed"] else "Did not pass"
        text(d, 1064, 805, f"{count} starts   /   ±15° sector", 24)
        text(d, 1542, 805, stamp, 20, COLORS[0] if result["passed"] else AMBER, anchor="rm")
        text(d, 1064, 845, f"Mean   {value(effect['mean'], j)}", 28, COLORS[2])
        text(
            d,
            1064,
            888,
            f"95% interval   {value(effect['ci'][0], j)} to {value(effect['ci'][1], j)}",
            22,
            LIGHT,
            False,
            limit=478,
        )
        text(
            d,
            32,
            941,
            "Simulation time    ·    Same initial state and goal    ·    Finished trials stay at the arrival pose",
            20,
            LIGHT,
            False,
        )
        text(d, 1568, 941, "MUJOCO   /   START NEAREST THE MEDIAN", 18, LIGHT, True, "rm")

    def clock(self, d, i):
        """Mark the finite hold continuously and label recovery from the first released decision."""
        a, b = 897, 1560

        def x(t):
            return a + (b - a) * t / (self.size - 1)

        d.rounded_rectangle((a, 102, b, 113), 5, GRID)
        d.rectangle((x(WARM), 102, x(WARM + HOLD), 113), COLORS[2])
        dot(d, x(i), 107, 9, PAPER, BG, 2)
        text(d, a, 72, status(i), 26, COLORS[2] if WARM <= i < WARM + HOLD else PAPER)
        text(d, b, 72, f"{i * self.dt:.2f} s", 26, anchor="rm")

    def frame(self, i, render):
        """Render every arm from the actual pose, including any terminal pose, at the same instant."""
        image = self.image.copy()
        d = ImageDraw.Draw(image)
        self.clock(d, i)
        ids = [min(i, len(q) - 1) for q in self.q]
        for arm, (x, col, t, q) in enumerate(zip(OFFSET, COLORS, ids, self.q, strict=True)):
            image.paste(render(q[t], arm, t), (x, 201))
            end = t == len(q) - 1
            if end:
                desc = "Arrived" if self.hit[arm] else "Window ended"
                label = f"{desc} at {t * self.dt:.2f} s"
            else:
                label = f"{np.linalg.norm(self.goal - q[t, :2]):.2f} units to goal"
            text(d, x + 19, 583, label, 24, col if end else PAPER)
            if arm and WARM <= t < WARM + HOLD and not end:
                text(d, x + W - 18, 583, "EDIT ON", 20, col, anchor="rm")
            p = self.paths[arm][: t + 1]
            if t:
                d.line([tuple(a) for a in p], fill=col, width=5, joint="curve")
            dot(d, *p[-1], 8, col, BG, 2)
        # Match the exact endpoint used for the summary, even while the bodies recover.
        through = min(i, WARM + HOLD)
        first, last = [self.series[m][min(through, ids[m])] for m in (0, 2)]
        shown = self.c["sign"] * (last - first) + 0.0
        text(d, 1064, 708, value(shown, self.j), 36, COLORS[2])
        where = "at release" if i >= WARM + HOLD else "so far"
        text(d, 1542, 708, where, 22, LIGHT, False, "rm")
        text(d, 1064, 750, RESULTS[self.j].capitalize(), 24, limit=482)
        return image
