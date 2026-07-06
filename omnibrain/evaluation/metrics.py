"""Per-task success predicates (spec §7.1).

A trial is a "success" iff the appropriate predicate returns True. These are
callables so they can be reused in both training and evaluation — same code,
same definition of success.
"""

from __future__ import annotations

import math


def within_tolerance(actual: float, target: float, tol: float) -> bool:
    return abs(actual - target) <= tol


def reach_success(
    end_effector_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    tol_cm: float = 5.0,
) -> bool:
    """5cm tolerance per spec §7.1."""
    dx = end_effector_xyz[0] - target_xyz[0]
    dy = end_effector_xyz[1] - target_xyz[1]
    dz = end_effector_xyz[2] - target_xyz[2]
    dist_m = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist_m <= (tol_cm / 100.0)


def grasp_success(
    object_xyz: tuple[float, float, float],
    goal_xyz: tuple[float, float, float],
    tol_cm: float = 5.0,
) -> bool:
    """Object CoM within tol of goal XY (Z ignored for tabletop tasks)."""
    dx = object_xyz[0] - goal_xyz[0]
    dy = object_xyz[1] - goal_xyz[1]
    dist_m = math.sqrt(dx * dx + dy * dy)
    return dist_m <= (tol_cm / 100.0)


def push_success(
    object_xyz: tuple[float, float, float],
    goal_xyz: tuple[float, float, float],
    tol_cm: float = 15.0,
) -> bool:
    """Final XY within 15cm of goal (more lenient for push tasks)."""
    dx = object_xyz[0] - goal_xyz[0]
    dy = object_xyz[1] - goal_xyz[1]
    dist_m = math.sqrt(dx * dx + dy * dy)
    return dist_m <= (tol_cm / 100.0)


def navigate_success(
    base_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    tol_cm: float = 30.0,
) -> bool:
    """Base within 30cm of target (mobile bases)."""
    dx = base_xyz[0] - target_xyz[0]
    dy = base_xyz[1] - target_xyz[1]
    dist_m = math.sqrt(dx * dx + dy * dy)
    return dist_m <= (tol_cm / 100.0)


# No safety success criterion — a safety shutdown is always a *failure*.


__all__ = [
    "within_tolerance",
    "reach_success",
    "grasp_success",
    "push_success",
    "navigate_success",
]
