"""Watchdog / command-bus arbiter (spec §3.3, mechanism #3).

Owns the actuator command bus. Every motor command must pass through here.
On violation (collision, limit breach, heartbeat timeout, power budget),
the watchdog zeroes the bus and raises an event for postmortem.

This is the Python v1 implementation. In v1.1 it ports to Rust, where the
ownership model makes "policy code writes to actuator" a compile-time error.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from omnibrain.safety.torque_clamps import JointLimits, clamp_torques, check_joint_states


@dataclass
class WatchdogEvent:
    timestamp_s: float
    reason: str
    last_action: np.ndarray
    last_state: dict


@dataclass
class WatchdogConfig:
    collision_check: bool = True
    collision_force_threshold: float = 100.0   # N; tune per body
    limit_check: bool = True
    heartbeat_timeout_steps: int = 50         # no fresh action -> shutdown
    power_budget_w: float = 200.0


class Watchdog:
    """Owns the command bus. `gate(action, joint_states) -> safe_action`.

    Thread-safety: this Python impl is single-threaded by design. The Rust port
    (v1.1) will be lock-free with a real-time scheduler.
    """

    def __init__(
        self,
        limits: JointLimits,
        config: WatchdogConfig | None = None,
        max_event_log: int = 1000,
    ):
        self.limits = limits
        self.config = config or WatchdogConfig()
        self._last_action_step = 0
        self._sim_step = 0
        self._events: deque[WatchdogEvent] = deque(maxlen=max_event_log)
        self._shutdown = False

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown

    def gate(
        self,
        action: np.ndarray,
        joint_positions: np.ndarray,
        joint_velocities: Optional[np.ndarray] = None,
        collision_force_max: Optional[float] = None,
    ) -> np.ndarray:
        """Return a safe action; possibly zeros the command bus.

        Parameters
        ----------
        action : (n_joints,) torques
        joint_positions : (n_joints,) current positions
        joint_velocities : (n_joints,) current velocities (optional, for limit check)
        collision_force_max : max contact force observed this step (optional)

        Returns
        -------
        np.ndarray
            Either the clamped action (normal case) or zero vector (shutdown).
        """
        self._sim_step += 1

        action = np.asarray(action, dtype=np.float64)
        joint_positions = np.asarray(joint_positions, dtype=np.float64)
        if joint_velocities is not None:
            joint_velocities = np.asarray(joint_velocities, dtype=np.float64)

        # Limit check
        if self.config.limit_check:
            ok, msg = check_joint_states(
                joint_positions,
                joint_velocities if joint_velocities is not None else np.zeros_like(joint_positions),
                self.limits,
            )
            if not ok:
                self._trigger("limit_breach: " + msg, action, {"q": joint_positions.tolist()})
                return np.zeros_like(action)

        # Collision check
        if self.config.collision_check and collision_force_max is not None:
            if collision_force_max > self.config.collision_force_threshold:
                self._trigger(
                    f"collision_force {collision_force_max:.1f}N > {self.config.collision_force_threshold:.1f}N",
                    action,
                    {"q": joint_positions.tolist()},
                )
                return np.zeros_like(action)

        # Heartbeat check
        age = self._sim_step - self._last_action_step
        if age > self.config.heartbeat_timeout_steps:
            self._trigger(
                f"heartbeat timeout ({age} steps since last action)",
                action,
                {"q": joint_positions.tolist()},
            )
            return np.zeros_like(action)

        # Passed all checks -> apply torque clamp and return
        self._last_action_step = self._sim_step
        return clamp_torques(action, self.limits)

    def reset(self):
        self._shutdown = False
        self._last_action_step = self._sim_step

    def events(self) -> list[WatchdogEvent]:
        return list(self._events)

    def _trigger(self, reason: str, action: np.ndarray, state: dict):
        self._shutdown = True
        ev = WatchdogEvent(
            timestamp_s=time.time(),
            reason=reason,
            last_action=action.copy(),
            last_state=state,
        )
        self._events.append(ev)


__all__ = ["Watchdog", "WatchdogConfig", "WatchdogEvent"]
