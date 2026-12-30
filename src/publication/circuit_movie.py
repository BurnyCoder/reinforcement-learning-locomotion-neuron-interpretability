"""Paired views of the original and the selected controller from the exact recipient state."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from locomotion.figures import PAPER
from locomotion.runtime import read

from .car_film import vehicle
from .circuit_checks import content, trajectory
from .hold_layout import BG, GRID, LIGHT, PANEL, dot, text
from .hold_scene import COLORS

NAME = "ars-suppression"
SIZE = (1600, 1000)
RATE = 25
ROOT = Path("results/ars-circuit")
ACCENTS = (COLORS[0], COLORS[2], COLORS[1], COLORS[2])


def visits(rows, choice):
    """The earlier visit precedes the later one. Unmatched resets have no intervention pair."""
    records = []
    for row in rows:
        times = row["matched"]["steps"] if row["matched"] else []
        original, new = [row["arms"][k]["delay"] for k in ("original", choice)]
        if len(times) not in (0, 2):
            raise ValueError("Invalid pair size")
        for j, (step, a, b) in enumerate(zip(times, original, new, strict=True)):
            records.append(
                {
                    "start": row["index"],
                    "visit": j,
                    "step": step,
                    "original": a,
                    "new": b,
                    "difference": b - a,
                }
            )
    return records


def choose(records):
    """Closest visit to the pooled median gap. Do not select by sign, speed or success."""
    median = np.median([r["difference"] for r in records])
    return min(records, key=lambda r: (abs(r["difference"] - median), r["start"], r["visit"]))


def frame_data(p, t):
    """Time is decisions since the common recipient state, including the terminal state."""
    n = len(p["commands"])
    x, v = p["states"][min(t, n)]
    if t >= n:
        return float(x), float(v), None, "Arrived" if p["hit"] else "Time limit"
    return float(x), float(v), float(p["commands"][t]), None


def paths(root, choice, trial, item):
    """Recover every pose from recorded actions and a separately verified physical initial state."""
    file = f"{item['start']:04d}.npz"
    j, t = item["visit"], item["step"]
    if trial["index"] != item["start"] or trial["matched"]["steps"][j] != t:
        raise ValueError("Wrong filmed recipient")
    out = []
    with np.load(root / "circuit" / file, allow_pickle=False) as data:
        anchor = data["state"][t]
        for version in ("original", choice):
            for source, arm in (("suffix", "intact"), ("held", "held")):
                commands = data[f"{version}_{source}_{j}"]
                states, hit, reward = trajectory(anchor, commands)
                expected = trial["arms"][version]["suffix"][j][arm]
                if not (
                    hit == expected["hit"]
                    and len(commands) == expected["steps"]
                    and abs(reward - expected["score"]) < 1e-9
                ):
                    raise ValueError("Movie branch disagrees with score")
                if (
                    version == "original"
                    and arm == "intact"
                    and not np.array_equal(states, data["state"][t:])
                ):
                    raise ValueError("Unmodified filmed path changed")
                out.append({"states": states, "commands": commands, "hit": hit})
    for key, i in (("original", 0), ("new", 2)):
        if len(out[i + 1]["commands"]) - len(out[i]["commands"]) != item[key]:
            raise ValueError("Displayed intervention duration is wrong")
    return out


def verified(root):
    """Bind the example to the frozen record and all independently replayed successes and misses."""
    audit = read(root / "audit/circuit.json")
    for f, sha in audit["files"].items():
        if content(root / "circuit" / f) != sha:
            raise ValueError("Changed inputs for circuit illustration")
    s = read(root / "circuit/summary.json")
    if s["lock"] != content(root / "freeze.json"):
        raise ValueError("Unexpected frozen choice")
    choice = s["choice"]
    trials = read(root / "circuit/trials.json")
    items = visits(trials, choice)
    return choice, trials, items


class Contrast:
    """One clock for all four trajectories. All comparisons are within the same visit."""

    def __init__(self, panels, record, rate):
        self.panels = panels
        self.n = max(len(p["states"]) for p in panels)
        self.canvas = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.canvas)
        text(
            d,
            32,
            31,
            f"MOUNTAINCAR   /   ARS   /   START {record['start']:03d}   /   VISIT {record['visit'] + 1}",
            22,
            COLORS[0],
        )
        text(d, 32, 85, "Does silencing the same signal have the same effect?", 42, limit=1280)
        text(d, 1565, 34, f"{rate} decisions per second", 22, LIGHT, anchor="rm")
        for i, col in enumerate(ACCENTS):
            x, y = self.origin(i)
            d.rounded_rectangle((x, y, x + 754, y + 387), 16, fill=PANEL)
            dot(d, x + 24, y + 31, 8, col)
            tag = ("Original network", "Three-rule model")[i // 2]
            label = ("unchanged", ("unit 8" if i == 1 else "rule 8") + " held at zero")[i % 2]
            text(d, x + 46, y + 31, tag + "   /   " + label, 27, col, limit=685)
            text(d, x + 541, y + 90, "DECISIONS", 19, LIGHT)
            text(d, x + 541, y + 196, "VELOCITY", 19, LIGHT)
            text(d, x + 541, y + 278, "NEXT PUSH", 19, LIGHT)
            d.line((x + 548, y + 350, x + 726, y + 350), GRID, 9)
            d.line((x + 637, y + 339, x + 637, y + 361), PAPER, 2)
        text(d, 32, 963, "Added decisions when silenced", 25, LIGHT)
        text(d, 450, 963, f"Original   {record['original']:+d}", 28, COLORS[0])
        text(d, 760, 963, f"Three rules   {record['new']:+d}", 28, COLORS[1])
        text(d, 1565, 963, "From the same position and velocity", 21, LIGHT, anchor="rm")

    @staticmethod
    def origin(i):
        return 32 + (i % 2) * 780, 128 + (i // 2) * 404

    def frame(self, t):
        """Draw the current state and the action about to be applied, never a post-terminal push."""
        frame = self.canvas.copy()
        d = ImageDraw.Draw(frame)
        text(d, 1565, 85, f"{t} / {self.n - 1}", 29, PAPER, anchor="rm")
        for i, (p, c) in enumerate(zip(self.panels, ACCENTS, strict=True)):
            x, y = self.origin(i)
            pos, v, u, stop = frame_data(p, t)
            frame.paste(vehicle(pos, c), (x + 15, y + 60))
            text(d, x + 541, y + 124, str(min(t, len(p["commands"]))), 36, c)
            text(d, x + 541, y + 159, stop or "Running", 21, c if stop else LIGHT)
            text(d, x + 541, y + 231, f"{v:+.4f}", 30, PAPER)
            text(d, x + 541, y + 310, "—" if stop else f"{u:+.3f}", 30, PAPER)
            if u is not None:
                cx = x + 637 + 89 * u
                d.line((x + 637, y + 350, cx, y + 350), c, 8)
                dot(d, cx, y + 350, 7, c)
        return frame
