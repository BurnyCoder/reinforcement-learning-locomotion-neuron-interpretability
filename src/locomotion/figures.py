"""Publication figures from the same frozen pilot records used by the explorer.

All sizes below are in layout pixels. Draw at twice that resolution for print.
Pillow text anchors and measured labels keep axes aligned across installed fonts.
https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html
"""

from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

INK, MUTED, PAPER, RULE = "#102f35", "#476267", "#f7f8f2", "#c5d5d3"
TEAL, AMBER, BLUE, RUST = "#007464", "#ffd471", "#485ea8", "#b74724"
MINT, SOFT = "#72edc5", "#e2f0eb"
ARMS = (("actor", "Original policy"), ("shuffled", "Wrong target"),
        ("random", "Random actions"), ("zero", "Zero actions"))


@lru_cache(maxsize=128)
def _font(size, bold):
    """Prefer the explorer's system font, with common cross-platform alternatives."""
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else
                 ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(name, 2 * size)
        except OSError:
            continue
    return ImageFont.load_default(size=2 * size)


class Canvas:
    """A shared coordinate system for the overview and the longer poster."""

    def __init__(self):
        self.image = Image.new("RGB", (3200, 4000), PAPER)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, value, size=22, color=INK, bold=False, anchor="lm", width=None):
        """Fit each single-line label inside its own column, preserving alignment."""
        label = str(value)
        while width and self.draw.textlength(label, font=_font(size, bold)) > 2 * width and size > 11:
            size -= 1
        self.draw.text((2 * x, 2 * y), label, font=_font(size, bold), fill=color, anchor=anchor)

    def box(self, x, y, w, h, color):
        self.draw.rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), fill=color)

    def line(self, points, color=RULE, width=1):
        self.draw.line([(2*x, 2*y) for x, y in points], fill=color, width=2*width, joint="curve")

    def dot(self, x, y, radius, color):
        self.draw.ellipse((2*(x-radius), 2*(y-radius), 2*(x+radius), 2*(y+radius)), fill=color)


def _header(c, pilot):
    """Frame the scientific question separately from the measured pilot result."""
    c.box(0, 0, 1600, 168, INK)
    c.text(64, 39, "HYPERCURIOUS LAB     /     GOALREACHANT", 21, MINT, True)
    c.text(64, 105, "Can one neuron steer a walking Ant?", 60, PAPER, True, width=1110)
    c.text(1534, 48, "ENGINEERING PILOT", 22, AMBER, True, "rm")
    c.text(1534, 107, f"{pilot['starts']} paired starts", 34, PAPER, True, "rm", 330)


def _arrivals(c, p):
    """Report observed counts alongside full-range rates and a paired interval."""
    n = p["starts"]
    count = round(n * p["success"]["actor"])
    c.text(64, 222, f"The policy reached {count} of {n} original goals", 37, INK, True, width=825)
    left, span = 290, 396
    for percent in range(0, 101, 25):
        x = left + span * percent / 100
        c.line([(x, 294), (x, 548)], INK if not percent else RULE)
        c.text(x, 272, f"{percent}%", 19, MUTED, anchor="mm")
    for i, (key, label) in enumerate(ARMS):
        y = 322 + 66 * i
        rate = p["success"][key]
        c.text(64, y, label, 23, INK, i == 0, width=212)
        if rate:
            c.box(left, y-15, span * rate, 30, TEAL if i == 0 else BLUE)
        c.text(721, y, f"{round(n * rate)}/{n}", 22, MUTED)
        c.text(888, y, f"{rate:.1%}", 24, INK, True, "rm")
    lo, hi = p["ci"]
    c.text(64, 584, f"Original minus wrong target     {p['gain'] * 100:+.1f} percentage points",
           25, TEAL, True, width=825)
    c.text(64, 620, f"Approximate paired 95% bootstrap interval     {lo*100:+.1f} to {hi*100:+.1f} points",
           21, MUTED, width=825)


def _trajectory(c, trip):
    """Equal physical scales on both axes. The last logged frame precedes the final action."""
    c.line([(929, 205), (929, 630)])
    c.text(968, 222, f"Trip {trip['id']}  /  position in world units", 30, INK, True, width=566)
    points = trip["xy"]
    xs, ys = zip(*points, trip["goal"])
    cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
    scale = min(436 / max(0.1, max(xs)-min(xs)), 240 / max(0.1, max(ys)-min(ys)))
    left, right, top, bottom = 1028, 1532, 274, 554

    def project(x, y):
        return (left + right) / 2 + scale * (x-cx), (top + bottom) / 2 - scale * (y-cy)

    # A common grid interval keeps the physical distance legible at any zoom.
    step = 10 ** math.floor(math.log10(75 / scale))
    tick = next(v * step for v in (1, 2, 5, 10) if v * step * scale >= 75)
    c.box(left, top, right-left, bottom-top, "white")
    for i in range(-5, 6):
        xval, yval = (round(cx/tick)+i)*tick, (round(cy/tick)+i)*tick
        x, y = project(xval, yval)
        if left <= x <= right:
            c.line([(x, top), (x, bottom)], MUTED if xval == 0 else RULE)
            c.text(x, bottom+21, f"{xval:g}", 17, MUTED, anchor="mm")
        if top <= y <= bottom:
            c.line([(left, y), (right, y)], MUTED if yval == 0 else RULE)
            c.text(left-9, y, f"{yval:g}", 17, MUTED, anchor="rm")
    trace = [project(x, y) for x, y in points]
    c.line(trace, TEAL, 5)
    for x, y in trace:
        c.dot(x, y, 4, TEAL)
    for label, point, fill in (("A", trace[0], INK), ("B", project(*trip["goal"]), RUST)):
        c.dot(*point, 16, fill)
        c.text(*point, label, 19, "white", True, "mm")
    c.text(968, 615, "A   Start       B   Target       Dots   Sampled pre-action positions",
           19, MUTED, width=565)


def _flow(c, trip, pilot):
    """Summarize what the policy observes, computes and changes at each decision."""
    c.box(0, 660, 1600, 153, SOFT)
    states, units, actions = len(trip["obs"][0]), len(trip["h"][0]), len(trip["action"][0])
    nodes = ((f"{states} inputs", "Body state and goal offset"),
             (f"4 layers of {units//4} neurons", "Negative values become zero"),
             (f"{actions} motor commands", "Bounded between -1 and 1"),
             ("MuJoCo physics", "New pose and goal offset"))
    for i, (head, detail) in enumerate(nodes):
        x = 64 + 382 * i
        c.text(x, 713, head, 28, INK, True, width=317)
        c.text(x, 758, detail, 21, MUTED, width=317)
        if i < 3:
            c.line([(x+323, 733), (x+351, 733)], TEAL, 3)
            c.line([(x+340, 723), (x+351, 733), (x+340, 743)], TEAL, 3)
    c.box(0, 813, 1600, 87, INK)
    c.text(64, 856, f"Starts inside the target at reset     {pilot['time_zero']}", 22, MINT, True)
    c.text(1535, 856, "Pilot starts are excluded from final tests. Neuron roles remain unverified.",
           22, PAPER, anchor="rm", width=925)


def _neural_snapshot(c, trip):
    """Show every post-ReLU value and the bounded commands on the same recorded frame."""
    c.text(64, 957, f"Inside the controller at decision {trip['frames'][0]}", 35, INK, True)
    c.text(966, 957, "Motor commands", 32, INK, True)
    c.text(64, 1003, "Each cell is one neuron. Read across each row, then down.", 21, MUTED)
    responses = trip["h"][0]
    peak = max(responses)
    low, high = map(ImageColor.getrgb, ("#e0eae8", "#00564d"))

    def shade(value):
        fraction = value/peak if peak else 0
        return tuple(round(a + fraction * (b-a)) for a, b in zip(low, high))

    for layer in range(4):
        x = 65 + layer * 214
        c.text(x, 1047, f"Layer {layer+1}", 21, TEAL, True)
        for i, value in enumerate(responses[256*layer:256*(layer+1)]):
            c.box(x + 11*(i % 16), 1075 + 11*(i // 16), 10, 10, shade(value))
    c.text(64, 1285, "Activation", 19, MUTED)
    c.text(203, 1285, "0", 18, MUTED, anchor="rm")
    for i in range(224):
        c.box(215+i, 1277, 1, 17, shade(peak*i/223))
    c.text(456, 1285, f"{peak:.3g}    Shared scale across all four layers", 19, MUTED)
    c.line([(929, 943), (929, 1298)])
    for v in (-1, 0, 1):
        x = 1283 + v*138
        c.line([(x, 1026), (x, 1298)], INK if v == 0 else RULE)
        c.text(x, 1000, str(v), 19, MUTED, anchor="mm")
    for i, (motor, value) in enumerate(zip(trip["motors"], trip["action"][0], strict=True)):
        y = 1040 + 34*i
        c.text(968, y, motor.replace("_", " "), 20)
        c.box(1283 + 138*min(value, 0), y-9, 138*abs(value), 18, TEAL if value >= 0 else RUST)
        c.text(1533, y, f"{value:+.3f}", 19, INK, True, "rm")


def signed_displacements(trial):
    """Use the H3 world-axis projection for every saved step, relative to the reference."""
    dx, dy = (b-a for a, b in zip(trial["goal"], trial["donor"], strict=True))
    length = math.hypot(dx, dy)
    return [[((x-x0)*dx + (y-y0)*dy)/length
             for (x, y), (x0, y0) in zip(trial[name], trial["original"], strict=True)]
            for name in ("edited", "random")]


def _intervention(c, steering):
    """Show both shifts around the same zero line without inferring an effect from one run."""
    c.line([(64, 1337), (1535, 1337)])
    c.text(64, 1384, "One decision with a changed neuron", 33, INK, True)
    c.text(966, 1384, "How to read this test", 31, INK, True)
    lines = ("Keep the original goal. Replace one response",
             "with its value for the alternative goal, then",
             "let the unchanged policy continue.",
             "Compare a random change of the same size.",
             "Positive displacement is toward the donor",
             "side. One replay cannot establish steering.")
    for i, line in enumerate(lines):
        c.text(968, 1444+i*36+(i//3)*16, line, 22, MUTED, width=555)
    trial = steering.get("example")
    if not trial:
        c.text(64, 1510, "Awaiting a paired replay.", 24, MUTED)
        return
    series = signed_displacements(trial)
    size = max(abs(v) for row in series for v in row)
    tick = 10**(math.floor(math.log10(size))-1) if size else 1
    half = math.ceil(size/tick)*tick if size else 1
    phase = steering["phase"].capitalize()
    c.text(64, 1431, f"{phase}   /   Layer {trial['layer']+1}, unit {trial['unit']+1}   /   Shift from original path in world units",
           21, MUTED, width=825)
    c.text(968, 1696, f"One example from {steering['starts']} starts and {steering['units']} units per start.",
           19, TEAL, True, width=565)
    left, right, zero, height = 203, 880, 1554, 78
    for sign in (-1, 0, 1):
        y = zero - sign*height
        c.line([(left, y), (right, y)], INK if sign == 0 else RULE)
        c.text(left-12, y, f"{sign*half:.3g}", 18, MUTED, anchor="rm")
    for step in range(len(series[0])):
        x = left + step*(right-left)/(len(series[0])-1)
        c.text(x, 1658, str(step), 17, MUTED, anchor="mm")
    for index, (values, color, label) in enumerate(zip(series, (TEAL, RUST), ("Neuron swap", "Random change"))):
        path = [(left+i*(right-left)/(len(values)-1), zero-v*height/half) for i, v in enumerate(values)]
        c.line(path, color, 3)
        for x, y in path:
            c.dot(x, y, 5, color)
        c.text(411 + 207*index, 1696, label, 20, color, True)
    c.text(64, 1696, "Decision after swap", 19, MUTED)


def _footer(c, p):
    """Show secondary task measures without using accumulated reward as a success proxy."""
    c.box(0, 1733, 1600, 193, SOFT)
    columns = (64, 395, 605, 810)
    for x, title in zip(columns, ("Pilot condition", "Mean steps", "Progress", "Unhealthy")):
        c.text(x, 1760, title, 19, TEAL, True, "lm" if x == 64 else "rm")
    for i, (key, title) in enumerate(ARMS):
        stat = p["metrics"][key]
        row = (title, f"{stat['steps']:.1f}", f"{stat['progress']:+.3f}", f"{stat['unhealthy']:.1%}")
        for x, value in zip(columns, row):
            c.text(x, 1798+i*33, value, 19, INK, anchor="lm" if x == 64 else "rm")
    for i, line in enumerate(("Progress is the mean decrease in distance to the",
                              "original target, in world units. Misses count at the",
                              "step limit. Unhealthy is the fraction of trips with",
                              "at least one failed simulator health check.")):
        c.text(968, 1773+i*37, line, 21, INK, width=565)
    c.text(64, 1962, "Libor “Burny” Burian    /    Hypercurious Lab", 20, INK, True)
    c.text(1535, 1962, "Source    results/ant-sb3/pilot    +    results/ant-sb3/steering", 19, MUTED, anchor="rm")


def render_figures(base: Path, data: dict):
    """Publish only a completed pilot with a real trace, without importing inference code."""
    pilot, trip = data.get("pilot"), data.get("example")
    if not pilot or not pilot.get("complete") or not trip or not trip.get("xy"):
        return
    c = Canvas()
    _header(c, pilot)
    _arrivals(c, pilot)
    _trajectory(c, trip)
    _flow(c, trip, pilot)
    _neural_snapshot(c, trip)
    _intervention(c, data.get("steering", {}))
    _footer(c, pilot)
    docs = base / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    overview = c.image.crop((0, 0, 3200, 1800)).resize((1600, 900), Image.Resampling.LANCZOS)
    for name, image in (("overview", overview), ("poster", c.image)):
        temp = docs / f"{name}.tmp"
        image.save(temp, format="PNG")
        temp.replace(docs / f"{name}.png")
