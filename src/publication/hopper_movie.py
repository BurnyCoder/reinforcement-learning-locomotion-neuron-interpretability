"""Side elevation from actual Hopper poses, at a common world scale and clock.

The original joint lengths, signs and pivots come from the pinned v3 model.
https://github.com/openai/gym/blob/v0.21.0/gym/envs/mujoco/assets/hopper.xml
Check every displayed endpoint against MuJoCo before creating any media.
"""

import numpy as np
from PIL import Image, ImageDraw

from locomotion.freeze import fingerprint
from locomotion.runtime import read

from .blind import summary_hash
from .hold_layout import BG, GRID, LIGHT, PANEL, SIZE, dot, text
from .hold_scene import COLORS

NAME = "hopper-speed"
RATE = 25
VIEWS = ("original", "dense-1-0", "target-1")
RADII = np.array([0.05, 0.05, 0.04, 0.06])


def indices(n, dt):
    """The first and last frame depict real poses at exact multiples of the movie clock."""
    stride = round(1 / (dt * RATE))
    if n % stride or abs(dt * stride * RATE - 1) > 1e-10:
        raise ValueError("Incompatible step duration")
    return np.arange(0, n + 1, stride)


def selection(result):
    """Use only the second candidate's paired effect, with the frozen tie break."""
    s = result["per_start"]
    d = np.subtract(s["target-1"], s["original"])
    i = int(np.argmin(np.abs(d - np.median(d))))
    if result["example"] != i:
        raise ValueError("Selected start disagrees with median rule")
    return i


def segments(q):
    """Return torso, thigh, shin and foot capsule endpoints in the sagittal plane."""
    theta = q[..., 2]

    def down(a):
        return np.stack([-np.sin(a), -np.cos(a)], axis=-1)

    torso = q[..., :2]
    hip = torso + 0.20 * down(theta)
    theta = theta - q[..., 3]
    knee = hip + 0.45 * down(theta)
    theta = theta - q[..., 4]
    ankle = knee + 0.50 * down(theta)
    theta = theta - q[..., 5]
    axis = np.stack([np.cos(theta), -np.sin(theta)], axis=-1)
    pairs = [
        (2 * torso - hip, hip),
        (hip, knee),
        (knee, ankle),
        (ankle - 0.13 * axis, ankle + 0.26 * axis),
    ]
    return np.stack([np.stack(pair, axis=-2) for pair in pairs], axis=-3)


def verify_geometry(q, lines):
    """Compare the segment plot with independent rigid body transformations."""
    import mujoco as mj

    from transfer.legacy import asset

    model = mj.MjModel.from_xml_path(str(asset("hopper").resolve()))
    state = mj.MjData(model)
    np.testing.assert_allclose(model.geom_size[1:, 0], RADII)
    err = 0.0
    for pose, want in zip(q.reshape(-1, 6), lines.reshape(-1, 4, 2, 2), strict=True):
        state.qpos[:] = pose
        mj.mj_forward(model, state)
        c = state.geom_xpos[1:][:, [0, 2]]
        half = state.geom_xmat[1:].reshape(-1, 3, 3)[:, [0, 2], 2] * model.geom_size[1:, 1:2]
        got = np.stack([c + half, c - half], axis=1)
        # Capsule endpoint order has no effect on the physical geometry.
        diff = np.minimum(abs(want - got).max((1, 2)), abs(want - got[:, ::-1]).max((1, 2)))
        err = max(err, float(diff.max()))
    if err > 1e-6:
        raise ValueError(f"Geometry discrepancy {err}")
    return err


def evidence(root):
    """Rebuild the figure directly from full-resolution records, independent of model calls."""
    data = read(root / "summary.json")
    i = selection(data)
    path = root / f"trips/{i:03}.npz"
    digest = fingerprint(path)
    if data["files"][path.name] != digest:
        raise ValueError("Recording changed")
    with np.load(path, allow_pickle=False) as rec:
        ids = [rec["names"].tolist().index(label) for label in VIEWS]
        q = rec["positions"]
        np.testing.assert_array_equal(q[:, :, 0], rec["x"][ids])
        np.testing.assert_array_equal(q[:, 0], np.broadcast_to(q[0, 0], q[:, 0].shape))
        dt = float(rec["dt"])
        steps = indices(q.shape[1] - 1, dt)
        distances = q[:, -1, 0] - q[:, 0, 0]
        np.testing.assert_allclose(
            distances[[0, 2]] / data["seconds"],
            [data["per_start"][k][i] for k in ("original", "target-1")],
        )
        meta = {
            "name": NAME,
            "start": i,
            "digest": digest,
            "path": "results/hopper-hold/trips/" + path.name,
            "durations": (rec["length"][ids] * dt).tolist(),
            "falls": rec["fell"][ids].tolist(),
            "distance": distances.tolist(),
            "source": summary_hash(root / "summary.json"),
        }
        return q[:, steps], data, meta


def frames(q, result, meta):
    """All three lanes share a stationary camera. Geometry and progress use one scale."""
    lines = segments(q)
    meta["geometry_error"] = verify_geometry(q, lines)
    x0 = q[0, 0, 0]
    x = lines[..., 0] - x0
    low = min(-0.4, float(x.min()) - 0.1)
    high = float(x.max()) + 0.15
    scale = min(1160 / (high - low), 156 / (float(lines[..., 1].max()) + 0.09))
    origin = 231 - low * scale
    floors = [305, 519, 733]
    template = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(template)
    text(d, 32, 31, f"HOPPER    /    PPO    /    START {meta['start']:03d}", 24, COLORS[0])
    text(d, 32, 85, "Does holding one neuron at zero change the pace?", 45, limit=1260)
    text(d, 1564, 32, "SIMULATED TIME    /    1×", 20, LIGHT, True, "rm")
    labels = (("Original", "No edit"), ("Random", "One direction"), ("L1 U233", "Held at zero"))
    for j, floor in enumerate(floors):
        d.rounded_rectangle((24, floor - 174, 1576, floor + 31), 18, PANEL)
        text(d, 46, floor - 105, labels[j][0], 31, COLORS[j])
        text(d, 46, floor - 64, labels[j][1], 22, LIGHT, False)
        d.line((210, floor, 1405, floor), LIGHT, 2)
        for t in range(int(np.ceil(low)), int(np.floor(high)) + 1):
            u = origin + t * scale
            d.line((u, floor - 161, u, floor), GRID, 1)
            text(d, u, floor + 14, str(t), 18, LIGHT, False, "mm")
        text(d, 1552, floor - 67, "distance", 20, LIGHT, False, "rm")
    text(d, 32, 808, "Across all starts", 27, COLORS[0])
    text(d, 32, 847, "Mean speed change", 23, LIGHT, False)
    text(d, 32, 880, "Units per second", 22, LIGHT, False)
    for k, (record, label) in enumerate(
        zip(
            result["tests"][1]["contrasts"],
            ["vs original", "vs similar neurons", "vs random directions"],
            strict=True,
        )
    ):
        u = 445 + 391 * k
        text(d, u, 806, label, 24, LIGHT)
        text(d, u, 848, f"{record['mean']:+.3f}", 33, COLORS[2])
        lo, hi = record["ci"]
        text(d, u, 887, f"95% interval  {lo:+.3f} to {hi:+.3f}", 21, LIGHT, False)
    text(
        d,
        32,
        934,
        "Shared horizontal scale   /   distance from the start   /   a fall freezes that lane",
        21,
        LIGHT,
        False,
    )
    for t in range(q.shape[1]):
        image = template.copy()
        d = ImageDraw.Draw(image)
        text(d, 1564, 84, f"{t / RATE:0.2f} s", 40, anchor="rm")
        for j, floor in enumerate(floors):
            current = q[j, t, 0] - x0
            u = origin + scale * current
            color = COLORS[j]
            d.line((origin, floor - 3, u, floor - 3), color, 6)
            text(d, 1552, floor - 106, f"{current:.2f}", 35, color, True, "rm")
            if meta["falls"][j] and t / RATE >= meta["durations"][j]:
                text(d, 1552, floor - 25, "Fell", 22, "#FFD089", True, "rm")
            pts = (lines[j, t] - [x0, 0]) * [scale, -scale] + [origin, floor]
            for (p, r), radius in zip(pts, RADII * scale, strict=True):
                d.line([tuple(p), tuple(r)], color, width=max(1, round(2 * radius)))
                for a, b in (p, r):
                    dot(d, a, b, radius, color)
            for a, b in pts[:3, 1]:
                dot(d, a, b, 4, BG, "#FFFFFF", 1)
            dot(d, u, floor - scale * q[j, t, 1], 4, "#FFFFFF")
        yield image
