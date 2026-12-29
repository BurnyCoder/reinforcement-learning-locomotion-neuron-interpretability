"""Rebuild an archived Ant trip in MuJoCo without a policy or simulation steps.

Run from the repository root with PYTHONPATH=src and python -m locomotion.movie.
"""

from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .ant import Ant, GOAL_THRESHOLD
from .figures import AMBER, INK, MINT, MUTED, PAPER, _font
from .freeze import fingerprint
from .runtime import ROOT, read

WIDTH, HEIGHT = 724, 388


def _trip(directory,miss=False):
    """Use the explorer's first eligible start, regardless of arrival or failure."""
    for path in sorted(directory.glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(path, allow_pickle=False) as rec:
            n = len(rec["action"])
            if n < 2:  # A time-zero hit has an observation but no action or movement.
                continue
            xy, obs, goal, final = (rec[key] for key in ("xy", "obs", "goal", "final_xy"))
        if xy.shape != (n, 2) or obs.shape != (n, 29) or goal.shape != (2,) or final.shape != (2,):
            raise ValueError(f"Unexpected archived trajectory in {path}")
        if not np.allclose(obs[:, -2:], goal - xy, rtol=0, atol=1e-10):
            raise ValueError("The goal offsets do not match the recorded positions")
        # A terminal XY pair locates the last result but cannot determine a final pose.
        distance = float(np.linalg.norm(final - goal))
        if miss and distance <= GOAL_THRESHOLD:
            continue
        if not np.isfinite(distance) or (np.linalg.norm(goal - xy, axis=1) <= GOAL_THRESHOLD).any():
            raise ValueError("Invalid first-arrival record")
        sidecar = path.with_name(path.stem + "-actor.json")
        if sidecar.exists():
            row = read(sidecar)
            if (row["trace_digest"] != fingerprint(path) or row["steps"] != n
                    or row["hit"] != (distance <= GOAL_THRESHOLD)):
                raise ValueError(f"Trace disagrees with {sidecar}")
        return path.stem, xy, obs, goal, distance
    return None


def _camera(model, xy, goal):
    """A fixed oblique view keeps the start-to-goal axis horizontal throughout."""
    # MuJoCo's right vector is (sin(azimuth), -cos(azimuth), 0).
    # https://github.com/google-deepmind/mujoco/blob/2.3.7/src/engine/engine_vis_visualize.c
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    bearing = np.arctan2(*(goal - xy[0])[::-1])
    cam.azimuth = np.degrees(bearing) + 90
    cam.elevation = -36
    basis = np.array([[np.cos(bearing), np.sin(bearing)], [-np.sin(bearing), np.cos(bearing)]])
    projected = np.vstack([xy, goal]) @ basis.T
    cam.lookat[:2] = (projected.max(0) + projected.min(0)) / 2 @ basis
    cam.lookat[2] = 0.49
    # Allow for the outstretched legs and the near side of the perspective view.
    across, depth = np.ptp(projected, axis=0) / 2
    tangent = np.tan(np.deg2rad(model.vis.global_.fovy) / 2)
    cam.distance = max((across + 1.24) * HEIGHT / WIDTH, 1.26 + .6 * depth) / tangent + depth + .85
    return cam


def _map(draw, xy, goal, index):
    """Draw the observed track to this point in world axes, using an equal XY scale."""
    points = np.vstack([xy, goal])
    middle = (points.min(0) + points.max(0)) / 2
    scale = 172 / (np.ptp(points, axis=0).max() + 2 * GOAL_THRESHOLD)
    mapped = (points - middle) * [scale, -scale] + [882, 223]
    draw.rounded_rectangle((760, 86, 1004, 334), 12, fill="#20464d")
    draw.text((882, 107), "TOP VIEW    /    +Y UP", font=_font(8, True), anchor="mm", fill=PAPER)
    for offset in range(-80, 81, 40):
        draw.line((882 + offset, 132, 882 + offset, 314), fill="#365960")
        draw.line((778, 223 + offset, 986, 223 + offset), fill="#365960")
    x, y = mapped[-1]
    r = scale * GOAL_THRESHOLD
    draw.ellipse((x - r, y - r, x + r, y + r), outline=AMBER, width=3)
    if index:
        draw.line([tuple(p) for p in mapped[: index + 1]], fill=MINT, width=4, joint="curve")
    x, y = mapped[0]
    draw.rectangle((x - 4, y - 4, x + 4, y + 4), fill=PAPER)
    x, y = mapped[index]
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=MINT, outline=INK, width=2)


def _frame(rgb, start, xy, goal, final, index, dt, speed):
    """Label the current sample separately from the recorded episode outcome."""
    canvas = Image.new("RGB", (1024, 564), INK)
    canvas.paste(Image.fromarray(rgb), (20, 86))
    draw = ImageDraw.Draw(canvas)
    _map(draw, xy, goal, index)
    draw.rectangle((0, 494, 1024, 564), fill=PAPER)

    def label(x, y, text, size, color=PAPER, right=False):
        draw.text((x, y), text, fill=color, anchor="rm" if right else "lm", font=_font(size, True))

    label(22, 27, f"GoalReachAnt   /   Pilot {start}", 14)
    rate="Half speed" if speed==0.5 else f"Sampled poses at {speed:g}× speed"
    label(22, 61, f"MuJoCo replay    ·    {rate}", 9, MINT)
    label(1002, 27, f"Pre-action pose {index + 1} of {len(xy)}", 11, right=True)
    label(1002, 60, f"Simulation time   {index * dt:.2f} s", 9, MINT, True)
    label(769, 357, "TARGET   (X, Y)", 8, AMBER)
    label(769, 387, f"({goal[0]:+.3f}, {goal[1]:+.3f})", 11)
    label(769, 426, "DISTANCE NOW", 8, MINT)
    label(769, 455, f"{np.linalg.norm(goal - xy[index]):.4f} units", 11)
    outcome = "First hit" if final <= GOAL_THRESHOLD else "No hit"
    label(22, 514, f"Trip result    /    {outcome} after {len(xy)} actions", 11, INK)
    label(22, 543, "The last pose shown precedes the final action.", 9, MUTED)
    label(1002, 514, f"Final distance   {final:.5f}", 10, INK, True)
    label(1002, 543, f"Arrival radius   {GOAL_THRESHOLD:.2f}", 9, MUTED, True)
    return canvas


def render_movie(base: Path,miss=False) -> Path | None:
    """Render the first nontrivial trip or the first miss in index order."""
    trip = _trip(base / ROOT / "pilot" / "trips",miss)
    if trip is None:
        return None
    start, xy, obs, goal, final = trip
    speed=5.0 if miss else 0.5
    # Keep both endpoints and use only actual pre-action records, even on a timeout.
    indices = np.linspace(0, len(xy) - 1, min(len(xy), 160)).round().astype(int)
    frames = []
    with closing(Ant()) as ant:
        ant.set_goal(goal)
        model, data, dt = ant.env.model, ant.env.data, ant.env.dt
        model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
        # These appearance changes affect only this offline renderer. The site
        # is a beacon. The separate top-view ring uses the actual arrival radius.
        model.mat_reflectance[:] = 0
        model.site_rgba[model.site("target").id] = [1, .61, .09, .6]
        camera = _camera(model, xy, goal)
        # https://github.com/google-deepmind/mujoco/blob/2.3.7/python/mujoco/renderer.py
        renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
        for i in indices:
            # https://mujoco.readthedocs.io/en/2.3.7/APIreference/APIfunctions.html#mj-forward
            # Restore all 15 position and 14 velocity coordinates before computing
            # the world transforms. mj_forward performs no integration.
            data.time = i * dt
            data.qpos[:2], data.qpos[2:], data.qvel[:] = xy[i], obs[i, :13], obs[i, 13:27]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append(_frame(renderer.render(), start, xy, goal, final, i, dt, speed))
        del renderer  # MuJoCo 2.3.7 releases its offscreen context on destruction.
    # https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#gif
    # Quantize cumulative time to GIF's 10 ms ticks so rounding does not accumulate.
    durations = (10*np.diff(np.rint(indices*100*dt/speed))).astype(int).tolist() + [1000]
    output = base / "docs" / ("miss.gif" if miss else "ant.gif")
    output.parent.mkdir(exist_ok=True, parents=True)
    pending = output.with_suffix(".gif.tmp")
    frames[0].save(pending, "GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0)
    pending.replace(output)
    return output


if __name__ == "__main__":
    render_movie(Path.cwd())
