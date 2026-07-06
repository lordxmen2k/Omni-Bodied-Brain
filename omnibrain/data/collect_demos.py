"""Teleop / scripted demo collection.

Phase 1 implementation. Today: notes for the two viable paths.

Scripted demos (recommended for v1):
    - Hand-written scripts per (body, task)
    - Kinematic IK for end-effector targets
    - Pro: deterministic, no human loop
    - Con: limited diversity

Teleop demos (optional, Month 2+):
    - VR controller mapped to robot joints, OR
    - MuJoCo passive viewer with mouse-driven end-effector
    - Pro: covers edge cases
    - Con: labor, hardware-dependent
"""

__all__: list[str] = []
