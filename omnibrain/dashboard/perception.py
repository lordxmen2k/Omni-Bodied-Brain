"""Detection helper. Builds a temporary mujoco.Renderer per call so the
caller's renderer state is never touched.
"""
from __future__ import annotations
import numpy as np
import mujoco


# Workspace validation envelope (everything we return must lie inside here).
WORKSPACE_X = (0.15, 0.80)
WORKSPACE_Y = (-0.55, 0.55)
WORKSPACE_Z_BALL = (0.02, 0.10)
WORKSPACE_Z_BUCKET = (-0.05, 0.20)


TARGET_SPECS = {
    "red_ball": {
        "kind": "dominant_warm",
        "min_r": 110,
        "r_minus_g": 25,
        "r_minus_b": 25,
        "min_pixels": 5,
    },
    "blue_bucket": {
        "kind": "dominant_cool",
        "min_b": 25,
        "b_minus_r": 20,
        "b_minus_g": 5,
        "min_pixels": 10,
    },
    # Quadruped finish drum: same red color as the Franka ball, but lives in
    # a different workspace (X up to ~5 m, no Franka arm in the way).
    "red_drum": {
        "kind": "dominant_warm",
        "min_r": 110,
        "r_minus_g": 25,
        "r_minus_b": 25,
        "min_pixels": 5,
    },
    # Quadruped start drum: G-dominant green (rgba 0.2 0.9 0.3). Same workspace
    # as the red drum. G must be well above R and B.
    "green_drum": {
        "kind": "dominant_green",
        "min_g": 150,
        "g_minus_r": 100,
        "g_minus_b": 80,
        "min_pixels": 5,
    },
}

# Per-target workspace envelope (when the global WORKSPACE_* constants are
# too Franka-specific to apply). Keyed by target name.
_TARGET_WORKSPACE = {
    "red_drum": {
        "x": (-0.5, 6.0),
        "y": (-1.0, 1.0),
        "z": (-0.1, 0.5),
        "force_z": 0.05,
    },
    "green_drum": {
        "x": (-0.5, 6.0),
        "y": (-1.0, 1.0),
        "z": (-0.1, 0.5),
        "force_z": 0.05,
    },
}


def _color_mask(rgb, spec):
    R = rgb[..., 0].astype(np.int32)
    G = rgb[..., 1].astype(np.int32)
    B = rgb[..., 2].astype(np.int32)
    if spec["kind"] == "dominant_warm":
        return ((R > spec["min_r"])
                & ((R - G) > spec["r_minus_g"])
                & ((R - B) > spec["r_minus_b"]))
    if spec["kind"] == "dominant_cool":
        return ((B > spec["min_b"])
                & ((B - R) > spec["b_minus_r"])
                & ((B - G) > spec["b_minus_g"]))
    if spec["kind"] == "dominant_green":
        return ((G > spec["min_g"])
                & ((G - R) > spec["g_minus_r"])
                & ((G - B) > spec["g_minus_b"]))
    raise ValueError(f"unknown kind {spec['kind']}")


def _centroid(mask):
    if mask.sum() < 1:
        return None
    ys, xs = np.where(mask)
    return float(xs.mean()), float(ys.mean())


def _pixel_to_world(u, v, depth_value, view, image_shape):
    """Unproject a single pixel back to world space using the view's exact
    basis (forward, right, up_perp). Convention: dir_cam[2] = -1 corresponds
    to "into the scene" along the camera's forward axis.
    """
    H, W = image_shape
    pos = np.array(view.pos, dtype=np.float64)
    forward = np.array(view.forward, dtype=np.float64)
    up = np.array(view.up, dtype=np.float64)
    frustum_h = float(view.frustum_top - view.frustum_bottom)
    fovy = 2.0 * np.arctan2(frustum_h / 2.0, float(view.frustum_near))
    up_perp = up - forward * np.dot(forward, up)
    n = np.linalg.norm(up_perp)
    if n < 1e-9:
        up_perp = np.array([0.0, 0.0, 1.0])
        up_perp = up_perp - forward * np.dot(forward, up_perp)
        n = np.linalg.norm(up_perp)
    up_perp /= n
    right = np.cross(forward, up_perp)
    right /= np.linalg.norm(right) + 1e-12
    tan_fovy_half = np.tan(fovy / 2.0)
    tan_fovx_half = tan_fovy_half * (W / H)
    nx = (u - W / 2.0) / (W / 2.0)
    ny = -(v - H / 2.0) / (H / 2.0)
    dir_cam = np.array([nx * tan_fovx_half, ny * tan_fovy_half, -1.0])
    dir_cam /= np.linalg.norm(dir_cam)
    dir_world = (dir_cam[0] * right
                 + dir_cam[1] * up_perp
                 + dir_cam[2] * (-forward))
    dir_world /= np.linalg.norm(dir_world) + 1e-12
    return pos + depth_value * dir_world


def redetect(model, data, targets, *, camera_config=None, width=640, height=480):
    """Render the scene from the configured camera, run color matching for
    each requested target, return {target_name: [x, y, z] or None}.

    Builds a temporary renderer. The caller's renderer is never touched.
    Depth rendering is toggled only on this temporary renderer and reset to
    RGB on the way out (try/finally).

    Returns the centroid pixel of the color mask unprojected through the
    depth buffer at that pixel. z is forced to a sensible floor value per
    target (0.045 for ball, 0.0 for bucket) so consumers can use the
    detected XY directly.
    """
    cfg = camera_config or {
        "azimuth": 140.0,
        "elevation": -25.0,
        "distance": 1.2,
        "lookat": [0.45, -0.10, 0.10],
    }
    cam = mujoco.MjvCamera()
    cam.azimuth = cfg["azimuth"]
    cam.elevation = cfg["elevation"]
    cam.distance = cfg["distance"]
    cam.lookat[:] = cfg["lookat"]

    out = {}
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for name in targets:
            spec = TARGET_SPECS.get(name)
            if spec is None:
                out[name] = None
                continue
            try:
                renderer.disable_depth_rendering()
                renderer.update_scene(data, camera=cam)
                rgb = renderer.render()
                renderer.enable_depth_rendering()
                renderer.update_scene(data, camera=cam)
                depth = renderer.render()
                renderer.disable_depth_rendering()
            except Exception:
                out[name] = None
                continue
            mask = _color_mask(rgb, spec)
            if int(mask.sum()) < spec.get("min_pixels", 1):
                out[name] = None
                continue
            uv = _centroid(mask)
            if uv is None:
                out[name] = None
                continue
            u, v = uv
            H, W = depth.shape
            d = float(depth[int(v), int(u)])
            if d <= 0 or d > 10 or np.isnan(d):
                out[name] = None
                continue
            view = renderer._scene.camera[0]
            world = _pixel_to_world(u, v, d, view, (H, W))
            world = np.asarray(world, dtype=np.float64)
            # Per-target workspace envelope. Falls back to the Franka defaults
            # for targets without an override entry.
            ws = _TARGET_WORKSPACE.get(name)
            if ws is None:
                ws = {
                    "x": WORKSPACE_X, "y": WORKSPACE_Y,
                    "z": WORKSPACE_Z_BALL if name == "red_ball" else WORKSPACE_Z_BUCKET,
                    "force_z": 0.045 if name == "red_ball" else 0.0,
                }
            if not (ws["x"][0] <= world[0] <= ws["x"][1]):
                out[name] = None
                continue
            if not (ws["y"][0] <= world[1] <= ws["y"][1]):
                out[name] = None
                continue
            if not (ws["z"][0] <= world[2] <= ws["z"][1]):
                out[name] = None
                continue
            world[2] = ws["force_z"]
            out[name] = [float(world[0]), float(world[1]), float(world[2])]
    finally:
        try:
            renderer.disable_depth_rendering()
        except Exception:
            pass
    return out
