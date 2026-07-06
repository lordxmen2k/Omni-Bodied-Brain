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
    """Simple proportional controller for the 2-link fallback arm."""
    x, y, z = target_xyz
    r = np.sqrt(x * x + z * z)
    L1, L2 = 0.4, 0.35
    cos_q2 = np.clip((r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0)
    q2 = np.arccos(cos_q2)
    q1 = np.arctan2(z, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    cur_q = env.data.qpos[:2].copy()
    target_q = np.array([q1, q2])
    delta = target_q - cur_q
    return np.clip(delta * 0.5, -1.0, 1.0)


def collect_arm_demos(
    env_factory: Callable = FrankaReachEnv,
    n_episodes: int = 16,
    horizon: int = 50,
    seed: int = 0,
    policy: Optional[Callable] = None,
) -> list[dict]:
    """Collect (proprio, sub_goal_flat, action) tuples by running the scripted policy."""
    rng = np.random.default_rng(seed)
    policy = policy or scripted_arm_policy
    demos: list[dict] = []
    env = env_factory()
    try:
        for ep in range(n_episodes):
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
            for t in range(horizon):
                action = policy(env, target)
                proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
                demos.append(
                    {
                        "proprio": proprio,
                        "sub_goal_flat": sg_flat,
                        "action": action.astype(np.float32),
                    }
                )
                env.step(action)
    finally:
        env.close()
    return demos


__all__ = ["scripted_arm_policy", "collect_arm_demos"]