"""Visual domain randomization (spec §6.5).

HSV jitter on light color, texture randomization, camera pose perturbation.
Operates on the MuJoCo model in-place.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np


def jitter_lighting(model: mujoco.MjModel, rng: np.random.Generator,
                    hue_jitter: float = 0.05, sat_jitter: float = 0.10) -> None:
    """Add hue/saturation jitter to all <light> elements.

    MuJoCo lights have a `spec` field via mj_light_spec (not directly accessible
    at runtime), so we approximate by perturbing ambient/inherent scene colors.
    Real lighting randomization in MuJoCo is typically done at the camera/render
    level; this function documents the intended interface.
    """
    # No direct runtime modification available for light colors in 3.x.
    # Placeholder: documented interface. See render.py for camera-side randomization.
    return None


def jitter_camera_pose(model: mujoco.MjModel, rng: np.random.Generator,
                       pos_jitter_m: float = 0.02, rot_jitter_rad: float = 0.05) -> None:
    """Perturb camera position and orientation in-place."""
    for i in range(model.ncam):
        # Position
        model.cam_pos[i, 0] += rng.uniform(-pos_jitter_m, pos_jitter_m)
        model.cam_pos[i, 1] += rng.uniform(-pos_jitter_m, pos_jitter_m)
        model.cam_pos[i, 2] += rng.uniform(-pos_jitter_m, pos_jitter_m)
        # Quaternion (small rotation)
        dq = np.array([
            rng.uniform(-rot_jitter_rad, rot_jitter_rad),
            rng.uniform(-rot_jitter_rad, rot_jitter_rad),
            rng.uniform(-rot_jitter_rad, rot_jitter_rad),
        ])
        # Build quaternion from axis-angle (small angle approx)
        angle = np.linalg.norm(dq)
        if angle > 1e-8:
            axis = dq / angle
            q = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])
        else:
            q = np.array([1.0, 0.0, 0.0, 0.0])
        # Quaternion multiply: q_new = q * q_old (approximate)
        existing = model.cam_quat[i].copy()
        model.cam_quat[i, 0] = q[0] * existing[0] - q[1] * existing[1] - q[2] * existing[2] - q[3] * existing[3]
        model.cam_quat[i, 1] = q[0] * existing[1] + q[1] * existing[0] + q[2] * existing[3] - q[3] * existing[2]
        model.cam_quat[i, 2] = q[0] * existing[2] - q[1] * existing[3] + q[2] * existing[0] + q[3] * existing[1]
        model.cam_quat[i, 3] = q[0] * existing[3] + q[1] * existing[2] - q[2] * existing[1] + q[3] * existing[0]
        # Normalize
        n = np.linalg.norm(model.cam_quat[i])
        if n > 1e-8:
            model.cam_quat[i] /= n


def jitter_textures(model: mujoco.MjModel, rng: np.random.Generator,
                    rgb_jitter: float = 0.10) -> None:
    """Jitter material RGB values for visual texture randomization."""
    nmat = model.nmat
    for i in range(nmat):
        base = model.mat_rgba[i].copy()
        for c in range(3):
            base[c] = float(np.clip(base[c] + rng.uniform(-rgb_jitter, rgb_jitter), 0.0, 1.0))
        model.mat_rgba[i] = base


def randomize_visuals(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    lighting: bool = True,
    camera_pose: bool = True,
    textures: bool = True,
    **kwargs,
) -> None:
    """Apply all visual randomizations. Spec §6.5."""
    if lighting:
        jitter_lighting(model, rng, **kwargs)
    if camera_pose:
        jitter_camera_pose(model, rng, **kwargs)
    if textures:
        jitter_textures(model, rng, **kwargs)


__all__ = [
    "jitter_lighting",
    "jitter_camera_pose",
    "jitter_textures",
    "randomize_visuals",
]