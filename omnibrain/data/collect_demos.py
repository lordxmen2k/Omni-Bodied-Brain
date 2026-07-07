"""Synthetic demonstration collection (spec §4.1).

Wraps a scripted policy (proportional control toward a target) and yields
(proprio, sub_goal, action) tuples for BC pretraining. Real teleop demos
are gated on hardware availability (out of v1 scope).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.high_level.decoder_head import flatten_sub_goal
from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)


def scripted_arm_policy(env, target_xyz: np.ndarray) -> np.ndarray:
    """IK solution in ctrlrange units.

    For the kinematic fallback arm, action = qpos directly. Returns the joint
    angles that place the EE at target_xyz.

    MuJoCo's axis (0, 1, 0) with right-hand rule means positive q2 bends the
    forearm DOWNWARD (away from +z). To reach upward targets (positive z), we
    negate q2.
    """
    x, y, z = target_xyz
    r = np.sqrt(x * x + z * z)
    L1, L2 = 0.4, 0.35
    cos_q2 = np.clip((r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0)
    q2 = float(np.arccos(cos_q2))  # elbow bend magnitude
    # q1: shoulder angle. Positive q1 rotates upper arm from +x toward -z.
    # For target at +z, q1 must be negative (rotates upper arm from +x toward +z).
    q1 = float(np.arctan2(-z, x) - np.arctan2(L2 * np.sin(-q2), L1 + L2 * np.cos(-q2)))
    # q2: elbow relative rotation. To make forearm go UP (toward +z), q2 must be
    # negative (rotates forearm's +x toward +z).
    q2_signed = -q2
    return np.array([q1, q2_signed], dtype=np.float32)


def collect_arm_demos(
    env_factory: Callable = FrankaReachEnv,
    n_episodes: int = 16,
    horizon: int = 50,
    seed: int = 0,
    policy: Optional[Callable] = None,
    fresh_env_per_episode: bool = True,
    force_fallback: bool = True,
) -> list[dict]:
    """Collect (proprio, sub_goal_flat, action) tuples by running the scripted policy.

    `fresh_env_per_episode=True` creates a fresh env per episode so demos start
    from a clean state. Set False only when you want one persistent env (faster
    but state-bleed between episodes).

    `force_fallback=True` (default) forces the kinematic 2-link fallback env
    even if Menagerie is present. Set False to use real Franka (requires
    Open X-Embodiment or similar demos; the 2-link scripted policy won't work).
    """
    rng = np.random.default_rng(seed)
    policy = policy or scripted_arm_policy
    demos: list[dict] = []

    def _collect_one(env):
        target = np.array(
            [
                float(rng.uniform(0.3, 0.7)),
                0.0,
                float(rng.uniform(0.1, 0.4)),
            ]
        )
        env.target_xyz = target
        env._target_xyz = target
        env.reset(seed=int(rng.integers(0, 1_000_000)))
        sub_goal = SubGoal(
            target_type=TargetType.PIXEL_COORDS,
            target=(0.0, 0.0),
            primitive=Primitive.REACH,
            params={"p0": float(target[0]), "p1": float(target[2])},
            termination=Termination(time_budget_s=5.0),
        )
        sg_flat = flatten_sub_goal(sub_goal).numpy()
        out = []
        for t in range(horizon):
            action = policy(env, target)
            proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
            out.append(
                {
                    "proprio": proprio,
                    "sub_goal_flat": sg_flat,
                    "action": action.astype(np.float32),
                }
            )
            env.step(action)
        return out

    def _factory():
        if force_fallback:
            return env_factory(force_fallback=True)
        return env_factory()

    if fresh_env_per_episode:
        for ep in range(n_episodes):
            env = _factory()
            try:
                demos.extend(_collect_one(env))
            finally:
                env.close()
    else:
        env = _factory()
        try:
            for ep in range(n_episodes):
                demos.extend(_collect_one(env))
        finally:
            env.close()
    return demos


__all__ = ["scripted_arm_policy", "collect_arm_demos"]