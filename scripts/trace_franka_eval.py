"""Trace a single eval episode to see why BC fails."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import mujoco as mj

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.low_level.train_eval_franka_real import train_controller, collect_franka_demos
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.reproducibility import seed_everything

def main():
    seed_everything(42)
    print("=== Trace eval episode ===")

    print("Collecting demos...")
    demos = collect_franka_demos(n_episodes=128, horizon=20, seed=42)
    proprio_dim = 14
    subgoal_dim = 10
    action_dim = 7
    print(f"Training BC...")
    controller, loss, _ = train_controller(demos, proprio_dim, subgoal_dim, action_dim, steps=3000, lr=3e-4, hidden=256)
    print(f"BC loss: {loss:.4f}")

    # Eval single episode with trace
    target = np.array([0.55, 0.0, 0.45])
    env = FrankaReachEnv(force_fallback=False)
    env.target_xyz = target
    env._target_xyz = target
    env.reset(seed=42)
    env._init_to_safe_state()

    sg_flat = np.zeros(10, dtype=np.float32)
    sg_flat[0] = 1.0
    sg_flat[1] = 1.0
    sg_flat[2] = float(target[0])
    sg_flat[3] = float(target[1])
    sg_flat[4] = float(target[2])
    sg_flat[8] = 5.0 / 10.0
    sg_flat[9] = 0.5

    print(f"\nTarget: {target}")
    print(f"Initial EE: {env._end_effector_xyz()}")
    print(f"Initial qpos: {env.data.qpos}")
    print()

    controller.eval()
    cached_action = None
    for t in range(100):
        if t % 5 == 0 or cached_action is None:
            proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
            with torch.no_grad():
                cached_action = controller(
                    torch.from_numpy(proprio).unsqueeze(0),
                    torch.from_numpy(sg_flat).unsqueeze(0),
                ).squeeze(0).numpy()
            print(f"t={t} ctrl_action={cached_action.round(3).tolist()}")
        mj.mj_integratePos(env.model, env.data.qpos, cached_action, 1.0)
        for j in range(env.model.njnt):
            lo, hi = env.model.jnt_range[j]
            if hi > lo:
                env.data.qpos[j] = float(np.clip(env.data.qpos[j], lo, hi))
        env.data.qvel[:] = 0.0
        mj.mj_forward(env.model, env.data)
        ee = env._end_effector_xyz()
        dist = np.linalg.norm(ee - target)
        if t % 10 == 0:
            print(f"  t={t} ee={ee.round(3).tolist()} dist={dist:.3f}")
        if dist < 0.05:
            print(f"\n>>> SUCCESS at t={t}")
            break
    print(f"\nFinal dist: {dist:.4f}")


if __name__ == "__main__":
    main()