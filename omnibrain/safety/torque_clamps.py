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
    torque_max: tuple[float, ...]   # per joint, in joint order
    position_min: tuple[float, ...]
    position_max: tuple[float, ...]
    velocity_max: tuple[float, ...]

    def __post_init__(self):
        n = len(self.torque_max)
        if not (len(self.position_min) == len(self.position_max) == len(self.velocity_max) == n):
            raise ValueError(
                f"joint limit arrays must have equal length; got "
                f"torque={n}, pos_min={len(self.position_min)}, "
                f"pos_max={len(self.position_max)}, vel={len(self.velocity_max)}"
            )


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
    """Clamp per-joint torques to actuator-safe magnitudes.

    Symmetric clamp around 0 (electric motors / gearboxes don't care about sign
    for damage purposes). Non-finite values (NaN, Inf) are zeroed.
    """
    if torques.shape != (len(limits.torque_max),):
        raise ValueError(
            f"torques shape {torques.shape} does not match "
            f"joint count {len(limits.torque_max)}"
        )
    if not np.all(np.isfinite(torques)):
        return np.zeros_like(torques)
    cap = np.asarray(limits.torque_max, dtype=torques.dtype)
    return np.clip(torques, -cap, cap)


def check_joint_states(
    q: Sequence[float],
    v: Sequence[float],
    limits: JointLimits,
) -> tuple[bool, str]:
    """Return (ok, message). Used by the watchdog to decide on shutdown.

    ok=False means the joint state violates limits — the watchdog should zero
    the command bus. NaN and Inf values are always treated as violations.
    """
    n = len(limits.torque_max)
    if len(q) != n or len(v) != n:
        return False, f"state length mismatch (q={len(q)}, v={len(v)}, expected {n})"

    q_arr = np.asarray(q, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)

    if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(v_arr))):
        return False, f"non-finite state (NaN/Inf): q={q_arr.tolist()}, v={v_arr.tolist()}"

    pos_min = np.asarray(limits.position_min)
    pos_max = np.asarray(limits.position_max)
    if np.any(q_arr < pos_min) or np.any(q_arr > pos_max):
        return False, f"joint position out of range: q={q_arr.tolist()}"

    vel_max = np.asarray(limits.velocity_max)
    if np.any(np.abs(v_arr) > vel_max):
        return False, f"joint velocity out of range: v={v_arr.tolist()}"
    return True, "ok"


__all__ = [
    "JointLimits",
    "load_joint_limits",
    "clamp_torques",
    "check_joint_states",
]
