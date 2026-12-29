"""Offline cameras for the recorded MuJoCo experiment. Never integrates a physics step."""

from contextlib import closing, contextmanager

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from locomotion.ant import GOAL_THRESHOLD, Ant

W, H = 500, 356
COLORS = ("#6FE6CA", "#BFB4FF", "#FFA073")
COATS = np.array([[0.016, 0.63, 0.55], [0.41, 0.26, 0.78], [0.95, 0.26, 0.065]])


def style(model):
    """Style only the offline model, leaving all physical geometry as recorded."""
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    model.mat_reflectance[:] = 0
    model.vis.headlight.ambient[:] = 0.23
    # Retain the source floor UV coordinates. A grid makes translation visible under a moving camera.
    t = model.mat_texid[model.geom_matid[0]]
    start, w, h = model.tex_adr[t], model.tex_width[t], model.tex_height[t]
    tex = model.tex_rgb[start : start + 3 * w * h].reshape(h, w, 3)
    y, x = np.indices((h, w))
    tex[:] = [134, 133, 149]
    tex[(x < w // 2) == (y < h // 2)] = [123, 123, 139]
    tex[(y % (h // 2) < 1) | (x % (w // 2) < 1)] = [91, 100, 122]
    target = model.site("target").id
    model.site_type[target] = mj.mjtGeom.mjGEOM_CYLINDER
    model.site_size[target, :2] = GOAL_THRESHOLD, 0.006
    model.site_pos[target, 2] = 0.008
    model.site_rgba[target] = [1, 0.68, 0.015, 1]


def arrow(scene, data):
    """Anchor a gold arrow to the measured local x axis regardless of travel direction."""
    # https://mujoco.readthedocs.io/en/2.3.7/programming/visualization.html#scene-update
    torso = data.body("torso")
    rotation = torso.xmat.reshape(3, 3)
    origin = torso.xpos + rotation[:, 2] * 0.29
    v = rotation[:, 0]
    g = scene.geoms[scene.ngeom]
    kind = mj.mjtGeom.mjGEOM_ARROW
    mj.mjv_initGeom(
        g,
        kind,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([1.0, 0.75, 0.025, 1.0], np.float32),
    )
    mj.mjv_connector(g, kind, 0.046, origin - 0.12 * v, origin + 0.49 * v)
    scene.ngeom += 1


def project(camera, position):
    """Project through the monoscopic camera frustum, with y increasing down the image.

    https://mujoco.readthedocs.io/en/2.3.7/programming/visualization.html#cameras
    """
    delta = np.asarray(position) - camera.pos
    depth = camera.forward @ delta
    if depth <= 0:
        raise ValueError("Selected joint behind camera")
    offset = delta * (camera.frustum_near / depth)
    scale = H / (camera.frustum_top - camera.frustum_bottom)
    x = np.cross(camera.forward, camera.up) @ offset - camera.frustum_center
    return W / 2 + x * scale, (camera.frustum_top - camera.up @ offset) * scale


@contextmanager
def camera(goal, axis, *, elevation=-54, overlay=None):
    """One camera convention for all arms, looking down obliquely with goal to the right."""
    with closing(Ant()) as ant:
        ant.set_goal(goal)
        model, data, dt = ant.env.model, ant.env.data, ant.env.dt
        style(model)
        cam = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, cam)
        cam.azimuth = np.degrees(np.arctan2(axis[1], axis[0])) + 90
        cam.elevation, cam.distance = elevation, 3.8
        # https://github.com/google-deepmind/mujoco/blob/2.3.7/python/mujoco/renderer.py
        renderer = mj.Renderer(model, height=H, width=W)

        def frame(q, arm, i):
            """Restore every position and velocity. mj_forward computes the world transforms."""
            data.time = dt * i
            data.qpos[:], data.qvel[:] = q[:15], q[15:]
            model.geom_rgba[1:, :3] = COATS[arm]
            model.geom_rgba[1, :3] = COATS[arm] * 0.55
            cam.lookat[:] = q[0], q[1], 0.39
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            arrow(renderer.scene, data)
            anchor = overlay(renderer.scene, model, data) if overlay is not None else None
            image = Image.fromarray(renderer.render())
            if anchor is not None:
                # The ring stays visible even when the body hides the small 3D marker.
                camera = mj.mjv_averageCamera(*renderer.scene.camera)
                u, v = project(camera, anchor)
                brush = ImageDraw.Draw(image)
                for radius, color, width in ((21, "#10212A", 6), (19, "#FFE269", 3)):
                    brush.ellipse(
                        (u - radius, v - radius, u + radius, v + radius), outline=color, width=width
                    )
            return image

        try:
            yield frame, dt
        finally:
            renderer = None  # Release the OpenGL context in MuJoCo 2.3.7.
