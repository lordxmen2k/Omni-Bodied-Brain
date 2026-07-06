"""Smoke test — does the foundation work?

Run: python scripts/demo.py

What it does:
1. Sets up logging + seeds everything
2. Loads the Franka (or fallback) reach env
3. Wraps it with safety layer (torque clamps + watchdog)
4. Runs 50 random-action steps
5. Prints observation shape, action shape, last reward, watchdog event count

This is NOT training. It's the "does the loop close?" verification.
Expected output: env loads, steps return valid shapes, watchdog is clean
(unless random action was dangerous).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure we can import the package when run directly
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from omnibrain.environments import FrankaReachEnv
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig, load_joint_limits
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


FRANKA_FALLBACK_LIMITS = JointLimits(
    torque_max=(50.0, 50.0),
    position_min=(-3.14, -2.5),
    position_max=(3.14, 2.5),
    velocity_max=(10.0, 10.0),
)


def main():
    logger = setup_logging(run_name="demo_smoke")
    seed = seed_everything(seed=42)
    logger.info("seed=%d", seed)

    logger.info("loading FrankaReachEnv...")
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    obs, info = env.reset(seed=42)
    logger.info("obs keys: %s, action_space: %s", list(obs.keys()), env.action_space)

    # Use fallback limits — the body-specific YAML loader needs PyYAML which
    # is in requirements.txt but not in the smoke-test minimal install.
    limits = FRANKA_FALLBACK_LIMITS

    watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
    logger.info("watchdog armed (collision_check=False for smoke test)")

    total_reward = 0.0
    for step in range(50):
        action = env.action_space.sample().astype(np.float64)
        action_arr = np.asarray(action, dtype=np.float64)
        q = np.asarray(obs["proprioception"][: env.model.nq], dtype=np.float64)
        v = np.asarray(obs["proprioception"][env.model.nq:env.model.nq + env.model.nv], dtype=np.float64)
        safe_action = watchdog.gate(action_arr, q, v)
        clipped = np.clip(safe_action, env.action_space.low, env.action_space.high)
        obs, reward, terminated, truncated, info = env.step(clipped)
        total_reward += reward

        if step % 10 == 0:
            logger.info(
                "step=%d reward=%.4f ee=%s target=%s shutdown=%s",
                step,
                reward,
                obs["ee_xyz"].tolist(),
                obs["target_xyz"].tolist(),
                watchdog.is_shutdown,
            )

        if terminated or truncated:
            logger.info("episode ended: terminated=%s truncated=%s", terminated, truncated)
            break

    logger.info("total reward: %.4f", total_reward)
    logger.info("watchdog events: %d", len(watchdog.events()))
    if watchdog.events():
        for e in watchdog.events():
            logger.info("  - %s", e.reason)

    env.close()
    logger.info("demo OK")


if __name__ == "__main__":
    main()
