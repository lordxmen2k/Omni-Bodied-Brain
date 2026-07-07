"""Domain randomization curriculum (spec §6.5).

Starts narrow, widens as task success plateaus. The schedule is just a
dict-over-step mapping; the actual application is done by the trainer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RandConfig:
    """A snapshot of DR ranges at a given step."""

    mass_jitter: float = 0.20
    damping_jitter: float = 0.30
    friction_lo: float = 0.5
    friction_hi: float = 1.2
    motor_strength_jitter: float = 0.15
    camera_pos_jitter: float = 0.02
    camera_rot_jitter: float = 0.05
    texture_jitter: float = 0.10


class CurriculumScheduler:
    """Schedule that widens DR ranges as success plateaus.

    Usage:
        sched = CurriculumScheduler()
        for step in range(args.steps):
            cfg = sched.step(current_step=step, current_success_rate=last_50_avg)
            env.apply_dr(cfg)
    """

    # Widening factor per success plateau
    WIDEN_FACTOR = 1.5
    PLATEAU_WINDOW = 50   # steps to look back for success rate

    def __init__(self, plateau_threshold: float = 0.6):
        self.cfg = RandConfig()
        self.plateau_threshold = plateau_threshold
        self.success_history: list[float] = []

    def step(self, current_step: int, current_success_rate: Optional[float] = None) -> RandConfig:
        if current_success_rate is not None:
            self.success_history.append(current_success_rate)
            if len(self.success_history) > self.PLATEAU_WINDOW:
                self.success_history.pop(0)
            # Check for plateau above threshold
            if (
                len(self.success_history) == self.PLATEAU_WINDOW
                and min(self.success_history) >= self.plateau_threshold
            ):
                self._widen()
                self.success_history = []  # reset window
        return self.cfg

    def _widen(self) -> None:
        """Widen DR ranges by WIDEN_FACTOR. Capped at 1.0 max jitter."""
        self.cfg.mass_jitter = min(self.cfg.mass_jitter * self.WIDEN_FACTOR, 1.0)
        self.cfg.damping_jitter = min(self.cfg.damping_jitter * self.WIDEN_FACTOR, 1.0)
        # Widen friction range symmetrically around 0.8
        center = 0.85
        new_half = (center - self.cfg.friction_lo) * self.WIDEN_FACTOR
        self.cfg.friction_lo = max(0.0, center - new_half)
        self.cfg.friction_hi = min(2.0, center + new_half)
        self.cfg.motor_strength_jitter = min(self.cfg.motor_strength_jitter * self.WIDEN_FACTOR, 1.0)
        self.cfg.camera_pos_jitter = min(self.cfg.camera_pos_jitter * self.WIDEN_FACTOR, 0.20)
        self.cfg.camera_rot_jitter = min(self.cfg.camera_rot_jitter * self.WIDEN_FACTOR, 0.5)
        self.cfg.texture_jitter = min(self.cfg.texture_jitter * self.WIDEN_FACTOR, 0.5)


__all__ = ["RandConfig", "CurriculumScheduler"]