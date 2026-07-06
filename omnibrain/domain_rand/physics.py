"""Physics randomization (spec §6.5).

This is the most-mature piece of domain randomization in v1. Visual
randomization (visual.py) and curriculum scheduling (curriculum.py) are
stubbed pending Phase 1 training experiments.
"""

from __future__ import annotations

import numpy as np
import mujoco


def randomize_physics(
    model: mujoco.MjModel,
    rng: np.random.Generator,
    mass_jitter: float = 0.20,
    damping_jitter: float = 0.30,
    friction_range: tuple[float, float] = (0.5, 1.2),
    motor_strength_jitter: float = 0.15,
) -> None:
    """In-place physics randomization. Use range=0 (e.g., `mass_jitter=0`)
    to disable individual axes.

    Ranges match spec §6.5 defaults.
    """
    nbody = model.nbody
    # Body masses: skip body 0 (world). Add jitter% * nominal.
    for i in range(1, nbody):
        base = float(model.body_mass[i])
        factor = 1.0 + rng.uniform(-mass_jitter, mass_jitter)
        model.body_mass[i] = base * factor

    # Joint damping
    njnt = model.njnt
    for i in range(njnt):
        base = float(model.dof_damping[i]) if model.dof_damping[i] > 0 else 1.0
        factor = 1.0 + rng.uniform(-damping_jitter, damping_jitter)
        model.dof_damping[i] = base * factor

    # Friction (sliding, torsional, rolling) — single range, applied uniformly
    lo, hi = friction_range
    f = rng.uniform(lo, hi)
    model.geom_friction[:] = np.array([f, 0.005, 0.0001])

    # Motor strength: handled by actuator gear ranges in our envs. Apply
    # jitter to gear ratios.
    nu = model.nu
    for i in range(nu):
        base = float(model.actuator_gear[i, 0]) if model.actuator_gear.shape[1] > 0 else 1.0
        factor = 1.0 + rng.uniform(-motor_strength_jitter, motor_strength_jitter)
        if model.actuator_gear.shape[1] >= 1:
            model.actuator_gear[i, 0] = base * factor


__all__ = ["randomize_physics"]
