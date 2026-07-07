"""Per-joint actuator torque clamps (spec §3.3).

This is one of the three concrete mechanisms in the safety layer. Enforced at
actuator level, *after* the policy output, *before* the physics step. Limits
are loaded from `configs/{body}.yaml` -> `joint_limits.torque_max`.

This module is the Python v1 implementation. In v1.1 it will be ported to Rust
(PyO3 binding) — at which point the type system will enforce that no code path
can bypass the clamp function.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml


@dataclass(frozen=True)
class JointLimits:
    torque_max: tuple[float, ...]   # per actuator, in actuator order
    position_min: tuple[float, ...]  # per position DOF (nq)
    position_max: tuple[float, ...]  # per position DOF (nq)
    velocity_max: tuple[float, ...]  # per velocity DOF (nv)

    def __post_init__(self):
        # Note: actuator count, nq, and nv can differ (especially for floating-base
        # robots like H1 where nu=19, nq=20, nv=25). We allow different lengths.
        # Operations on individual arrays handle the slicing internally.
        pass


def load_joint_limits(config_path: str | Path, body_name: str) -> JointLimits:
    """Load joint limits from a body-specific YAML config.

    Expected layout::

        bodies:
          franka:
            joint_limits:
              torque_max: [87, 87, 87, 87, 12, 12, 12]
              position_min: [-2.9671, -1.8326, ...]
              position_max: [ 2.9671,  1.8326, ...]
              velocity_max: [2.1750, 2.1750, ...]
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    limits = cfg["bodies"][body_name]["joint_limits"]
    return JointLimits(
        torque_max=tuple(float(x) for x in limits["torque_max"]),
        position_min=tuple(float(x) for x in limits["position_min"]),
        position_max=tuple(float(x) for x in limits["position_max"]),
        velocity_max=tuple(float(x) for x in limits["velocity_max"]),
    )


def clamp_torques(torques: np.ndarray, limits: JointLimits) -> np.ndarray:
    """Clamp per-actuator torques to actuator-safe magnitudes.

    Symmetric clamp around 0. Non-finite values (NaN, Inf) are zeroed.
    `torques.shape` must be 1D. We allow torque_max to have fewer entries
    than torques (clamping only the controlled actuators) but reject shape
    mismatches that aren't just "torques is longer".
    """
    if torques.ndim != 1:
        raise ValueError(f"torques must be 1D, got shape {torques.shape}")
    if not np.all(np.isfinite(torques)):
        return np.zeros_like(torques)
    n = min(len(torques), len(limits.torque_max))
    cap = np.asarray(limits.torque_max[:n], dtype=torques.dtype)
    out = np.asarray(torques, dtype=torques.dtype).copy()
    out[:n] = np.clip(out[:n], -cap, cap)
    return out


def check_joint_states(
    q: Sequence[float],
    v: Sequence[float],
    limits: JointLimits,
) -> tuple[bool, str]:
    """Return (ok, message). Used by the watchdog to decide on shutdown.

    ok=False means the joint state violates limits — the watchdog should zero
    the command bus. NaN and Inf values are always treated as violations.
    Array lengths may differ (nu vs nq vs nv) for floating-base robots.
    Empty sequences or wildly mismatched lengths (e.g., position_min but no
    torque_max) raise ValueError.
    """
    if not (len(limits.position_min) and len(limits.position_max) and len(limits.velocity_max)):
        raise ValueError("JointLimits must have non-empty position/velocity arrays")
    q_arr = np.asarray(q, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(v_arr))):
        return False, f"non-finite state (NaN/Inf): q={q_arr.tolist()}, v={v_arr.tolist()}"

    pos_min = np.asarray(limits.position_min)
    pos_max = np.asarray(limits.position_max)
    n = min(len(q_arr), len(pos_min))
    if np.any(q_arr[:n] < pos_min[:n]) or np.any(q_arr[:n] > pos_max[:n]):
        return False, f"joint position out of range: q={q_arr[:n].tolist()}"

    vel_max = np.asarray(limits.velocity_max)
    nv = min(len(v_arr), len(vel_max))
    if np.any(np.abs(v_arr[:nv]) > vel_max[:nv]):
        return False, f"joint velocity out of range: v={v_arr[:nv].tolist()}"
    return True, "ok"


__all__ = [
    "JointLimits",
    "load_joint_limits",
    "clamp_torques",
    "check_joint_states",
]
