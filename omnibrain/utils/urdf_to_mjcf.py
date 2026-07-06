"""URDF -> MJCF conversion utility (stub).

We prefer MuJoCo Menagerie (already MJCF) per spec §5. If you must use a URDF
that's only available in URDF format, convert with `mujoco` itself:

    mujoco.MjModel.from_xml_path("robot.urdf")

works in modern MuJoCo. This module is a placeholder for richer conversion
needs (e.g., adding sites, sensors, or merging multiple bodies).
"""

from __future__ import annotations

import mujoco


def load_urdf_as_mjcf(urdf_path: str) -> mujoco.MjModel:
    """Load a URDF directly as MuJoCo supports it natively in 3.x."""
    return mujoco.MjModel.from_xml_path(urdf_path)


__all__ = ["load_urdf_as_mjcf"]
