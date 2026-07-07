"""Trace: one oracle episode, see why scripted policy doesn't reach target."""

from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from omnibrain.data.collect_demos import scripted_arm_policy
from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.evaluation.metrics import reach_success
from omnibrain.utils.reproducibility import seed_everything


def main():
    seed_everything(42)
    print("=== Single oracle episode trace ===\n")

    # Fixed target (one we know the IK works for)
    target = np.array([0.5, 0.0, 0.3])
    env = FrankaReachEnv(target_xyz=tuple(target))
    env.reset(seed=42)

    print(f"Target: {target}")
    print(f"qpos limits: shoulder={env.model.jnt_range[0]}, elbow={env.model.jnt_range[1]}")
    print(f"action_space: low={env.action_space.low}, high={env.action_space.high}")
    print()

    for t in range(50):
        action = scripted_arm_policy(env, target)
        obs, reward, terminated, truncated, _ = env.step(action)
        ee = env._end_effector_xyz()
        dist = np.linalg.norm(ee - target)
        succ = reach_success(tuple(ee), tuple(target))
        if t < 5 or t % 5 == 0:
            print(f"t={t:3d} qpos={env.data.qpos} action={action} ee={ee} dist={dist:.3f} succ={succ}")
        if terminated:
            print(f"\n>>> SUCCESS at t={t}")
            break
        if truncated:
            print(f"\n>>> TRUNCATED at t={t}")
            break

    ee = env._end_effector_xyz()
    print(f"\nFinal: ee={ee} dist={np.linalg.norm(ee - target):.3f}")
    env.close()


if __name__ == "__main__":
    main()