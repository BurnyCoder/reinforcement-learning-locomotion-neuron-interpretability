"""Plot measured PointMass paths together at a shared distance scale and clock."""

import numpy as np
from PIL import Image, ImageDraw

from locomotion.freeze import fingerprint
from locomotion.runtime import read
from supplement.point_design import FREE, HOLD, RADIUS

from .hold_layout import BG, GRID, LIGHT, PANEL, SIZE, dot, text
from .hold_scene import COLORS
from .holds import unit

# The XML defines independent horizontal and vertical slides and the centered target.
# https://github.com/google-deepmind/dm_control/blob/1.0.14/dm_control/suite/point_mass.xml
DT = 0.02
RATE = 20
NAME = "point-directions"
GOLD = "#FFD281"
HALF = 242


def series(state):
    """Select the original and the first matched random direction for each active neuron."""
    if state.shape != (35, 1 + HOLD + FREE, 4) or not np.isfinite(state).all():
        raise ValueError("Missing or invalid PointMass poses")
    if np.any(state[:, 0] != state[0, 0]):
        raise ValueError("Arms did not start together")
    return state[[[0, 10, 1], [0, 27, 18]], :, :2]


def bounds(paths):
    """Symmetric global extent with padding, rounded up to a shared 0.05-unit step."""
    return float(np.ceil(max(0.15, np.abs(paths).max() * 1.14) * 20) / 20)


def project(points, span, j):
    """Flip the image y-axis, preserving distances and angles at one scale."""
    return np.array([405 + 790 * j, 487]) + np.asarray(points) * [HALF / span, -HALF / span]


def panel(draw, j, i, paths, span, data):
    """The target is to scale. The three markers denote tracked centers."""
    choice = data["choices"][j]
    result = data["result"]
    offset = 32 + j * 790
    x, y = project([0, 0], span, j)
    draw.rounded_rectangle((offset, 151, offset + 746, 900), radius=22, fill=PANEL)
    text(draw, offset + 28, 192, unit(choice), 34, COLORS[2])
    text(draw, offset + 718, 192, f"Hold at {choice['level']:.3f}", 24, LIGHT, False, "rm")
    for k in (-span, -span / 2, 0, span / 2, span):
        u, v = project([k, k], span, j)
        draw.line((x - HALF, v, x + HALF, v), GRID, 1)
        draw.line((u, y - HALF, u, y + HALF), GRID, 1)
        if k:
            text(draw, x - HALF - 14, v, f"{k:+.2f}", 18, LIGHT, False, "rm")
            text(draw, u, y + HALF + 19, f"{k:+.2f}", 18, LIGHT, False, "mm")
    text(draw, x + HALF + 22, y, "x", 22, LIGHT, False, "mm")
    text(draw, x, y - HALF - 15, "y", 22, LIGHT, False, "mm")
    dot(draw, x, y, HALF * RADIUS / span, None, GOLD, 4)
    for k, trace in enumerate(paths[j]):
        coords = project(trace[: i + 1], span, j)
        if len(coords) > 1:
            draw.line([tuple(p) for p in coords], fill=COLORS[k], width=5, joint="curve")
    # Concentric markers distinguish coincident points, including the shared start.
    for k, trace in enumerate(paths[j]):
        a, b = project(trace[i], span, j)
        dot(draw, a, b, (14, 10, 6)[k], COLORS[k], BG, 1)
    if i >= HOLD:
        a, b = project(paths[j, 2, HOLD], span, j)
        dot(draw, a, b, 12, None, COLORS[2], 3)
    stat = result["tests"][3 * j]
    lo, hi = stat["ci"]
    draw.line((offset + 28, 774, offset + 718, 774), GRID, 2)
    text(draw, offset + 28, 811, f"Mean projected shift at release  ·  {result['n']} starts", 24, LIGHT)
    text(draw, offset + 28, 858, f"{stat['mean']:+.4f}", 36, COLORS[2])
    text(draw, offset + 718, 858, f"95% interval  [{lo:+.4f}, {hi:+.4f}]", 23, LIGHT, False, "rm", 451)


def frame(i, paths, data, span):
    """Draw only observations recorded through this index. Statistics stay fixed."""
    if i < 0 or i > HOLD + FREE:
        raise ValueError("Frame beyond recorded path")
    image = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(image)
    text(
        d,
        32,
        33,
        f"POINTMASS    /    FIXED TARGET    /    START {data['result']['example']:03d}",
        21,
        COLORS[0],
    )
    text(d, 32, 83, "One start, two interventions", 43, limit=730)
    phase = "HOLD" if i < HOLD else "RELEASE" if i == HOLD else "RECOVERY"
    text(
        d,
        1568,
        34,
        f"{phase}    {i * DT:.2f} s   /   {(HOLD + FREE) * DT:.2f} s",
        26,
        COLORS[2] if i <= HOLD else COLORS[0],
        True,
        "rm",
    )
    for x, k, title in [(815, 0, "Original"), (1000, 1, "Random draw 1"), (1280, 2, "Held neuron")]:
        dot(d, x, 88, 9, COLORS[k])
        text(d, x + 20, 88, title, 24, COLORS[k])
    d.rounded_rectangle((32, 124, 1568, 133), 4, fill=GRID)
    u = 32 + 1536 * HOLD / (HOLD + FREE)
    d.rectangle((32, 124, u, 133), fill=COLORS[2])
    dot(d, 32 + 1536 * i / (HOLD + FREE), 128, 10, "#FFFFFF")
    for j in (0, 1):
        panel(d, j, i, paths, span, data)
    dot(d, 46, 931, 9, None, GOLD, 3)
    text(d, 68, 931, f"Target radius {RADIUS:g}", 20, GOLD)
    text(
        d,
        800,
        931,
        f"Position in simulator units   ·   Release at {HOLD * DT:.2f} s",
        21,
        LIGHT,
        False,
        "mm",
    )
    text(d, 1568, 931, f"{DT * RATE:g}× speed", 21, LIGHT, True, "rm")
    return image


def evidence(root, data):
    """Regenerate the joint closest-to-median example and link the exact selected paths."""
    s = data["result"]
    shifts = np.asarray(s["projection"])
    i = int(np.abs(shifts - np.median(shifts, axis=0)).sum(axis=1).argmin())
    if i != s["example"]:
        raise ValueError("Incorrect illustrative reset")
    filename = root / "replicate" / f"{i:03d}.npz"
    with np.load(filename, allow_pickle=False) as record:
        paths = series(record["state"])
        ids = record["ids"]
    axes = np.asarray([c["direction"] for c in data["choices"]])
    np.testing.assert_array_equal(ids[[1, 18]], [c["index"] for c in data["choices"]])
    achieved = paths[:, 2, HOLD] - paths[:, 0, HOLD]
    np.testing.assert_allclose((axes * achieved).sum(axis=1), shifts[i], atol=1e-12)
    return paths, {
        "source": fingerprint(root / "replicate/summary.json"),
        "digest": fingerprint(filename),
        "start": i,
        "path": "results/point-hold/replicate/" + filename.name,
        "name": NAME,
        "seconds_per_pose": DT,
        "span": bounds(paths),
        "release": HOLD / RATE,
    }


def validate(root, data):
    """Reject outdated media, changed samples, changed timing or mislabeled arms."""
    _, source = evidence(root, data)
    clip = read(root / "movie.json")
    for k, v in {
        **source,
        "still": HOLD,
        "fps": RATE * 2,
        "poses": HOLD + FREE + 1,
        "size": list(SIZE),
    }.items():
        if clip[k] != v:
            raise ValueError(f"Stale PointMass film field {k}")
    for ext in (".gif", ".mp4", ".png"):
        path = root.parent.parent / "docs" / (NAME + ext)
        if fingerprint(path) != clip["sha256"][path.name]:
            raise ValueError("PointMass film digest mismatch")
    return clip
