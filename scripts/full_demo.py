"""End-to-end demo: the full pipeline from instruction -> sub-goal -> action -> safety.

Run: python scripts/full_demo.py

What it does:
1. Builds a high-level policy (TinyVLM + LoRA + decoder).
2. Builds a low-level controller.
3. Builds Franka reach env + safety watchdog.
4. Runs 1 episode: instruction -> high-level predicts SubGoal ->
   low-level executes -> safety layer gates -> env steps.
5. Reports episode metrics: success, sub-goals issued, safety shutdowns, steps.

This is the single command that exercises every layer of the architecture.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import time

import numpy as np
import torch
import mujoco

from omnibrain.environments import FrankaReachEnv
from omnibrain.evaluation.cross_embodiment import CrossEmbodimentEvaluator
from omnibrain.high_level.lora_adapter import build_lora
from omnibrain.high_level.policy import HighLevelPolicy
from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)
from omnibrain.high_level.vlm_backbone import TinyVLMBackbone
from omnibrain.low_level.controller import LowLevelController
from omnibrain.low_level.terminator import is_terminated
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


def _build_watchdog_from_env(env):
    """Build a watchdog with limits matching the actual env's nu/nq/nv.

    This adapts to whatever Franka variant the env loaded (Menagerie real
    Franka vs 2-link fallback) so the demo works in both cases.
    """
    nu = env.model.nu
    return JointLimits(
        torque_max=tuple([50.0] * nu),
        position_min=tuple(env.model.jnt_range[:, 0]),
        position_max=tuple(env.model.jnt_range[:, 1]),
        velocity_max=tuple([10.0] * env.model.nv),
    )


def main():
    logger = setup_logging(run_name="full_demo")
    seed = seed_everything(seed=42)
    logger.info("seed=%d", seed)

    # 1. Build high-level policy
    logger.info("=== Phase 1: High-level policy ===")
    backbone = TinyVLMBackbone(image_size=32)
    policy = HighLevelPolicy(backbone=backbone)
    policy.freeze_backbone()
    n_train = policy.trainable_param_count()
    logger.info("high-level trainable params: %d (backbone frozen)", n_train)

    # 2. Test high-level predict path
    test_image = torch.rand(1, 3, 32, 32)
    test_instruction = "reach the red cube"
    sub_goal = policy.predict(test_image, test_instruction)
    logger.info("high-level sub_goal: primitive=%s target=%s", sub_goal.primitive, sub_goal.target)
    assert sub_goal.primitive in Primitive

    # 3. Build low-level controller
    logger.info("=== Phase 2: Low-level controller ===")
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    env.reset(seed=42)
    # Real Menagerie Franka has initial qpos=0 which violates joint 4 range.
    # Snap to the model's keyframe 0 so the watchdog has a valid state to gate.
    if getattr(env, "_using_fallback", True) is False and env.model.nkey > 0:
        env.data.qpos[:] = env.model.key_qpos[0]
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
    proprio_dim = env.model.nq + env.model.nv
    subgoal_dim = 10
    action_dim = env.action_space.shape[0]
    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim)
    logger.info("low-level controller params: %d", controller.param_count())

    # 4. Build safety watchdog (limits derived from the actual env)
    logger.info("=== Phase 3: Safety layer ===")
    env_limits = _build_watchdog_from_env(env)
    watchdog = Watchdog(env_limits, WatchdogConfig(collision_check=False))
    logger.info("watchdog armed: torque_max=%s, n_joints=%d", env_limits.torque_max, len(env_limits.torque_max))

    # 5. Run an episode using the evaluator
    logger.info("=== Phase 4: End-to-end episode ===")
    ev = CrossEmbodimentEvaluator(n_episodes=1, max_subgoal_time_s=3.0)
    metrics = ev.run_episode(env, policy, controller, watchdog, image=test_image, instruction=test_instruction)
    logger.info(
        "episode: success=%s subgoals=%d steps=%d safety=%d elapsed=%.2fs",
        metrics.success, metrics.n_subgoals, metrics.steps,
        metrics.safety_shutdowns, metrics.elapsed_s,
    )

    env.close()
    logger.info("FULL DEMO OK")

    print("\n=== Summary ===")
    print(f"High-level trainable params:   {n_train:>10,}")
    print(f"Low-level controller params:   {controller.param_count():>10,}")
    print(f"Episode success:               {metrics.success}")
    print(f"Sub-goals issued:              {metrics.n_subgoals}")
    print(f"Steps executed:                {metrics.steps}")
    print(f"Safety shutdowns:              {metrics.safety_shutdowns}")
    print(f"Wall-clock seconds:            {metrics.elapsed_s:.2f}")
    print("\nAll layers wired. See omnibrain_spec_v2.md for next steps (Month 1 deliverable: reach success on Franka with VLM-generated sub-goals).")


if __name__ == "__main__":
    main()