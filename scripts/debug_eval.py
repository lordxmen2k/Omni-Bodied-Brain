"""Debug: simulate one eval episode and print state every step."""

from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from omnibrain.data.collect_demos import collect_arm_demos
from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.high_level.decoder_head import flatten_sub_goal
from omnibrain.high_level.sub_goal_decoder import (
    Primitive, SubGoal, TargetType, Termination,
)
from omnibrain.low_level.controller import LowLevelController
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.reproducibility import seed_everything


def main():
    seed_everything(42)
    print("=== Debug: full eval step ===\n")

    # Collect + train
    demos = collect_arm_demos(n_episodes=32, horizon=4, seed=42)
    controller = LowLevelController(4, 10, 2, hidden=64)
    optim = torch.optim.AdamW(controller.parameters(), lr=3e-4)
    for step in range(300):
        batch_idx = np.random.choice(len(demos), 32)
        proprio = torch.from_numpy(np.stack([demos[i]["proprio"] for i in batch_idx]))
        sg = torch.from_numpy(np.stack([demos[i]["sub_goal_flat"] for i in batch_idx]))
        target = torch.from_numpy(np.stack([demos[i]["action"] for i in batch_idx]))
        optim.zero_grad()
        pred = controller(proprio, sg)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        optim.step()

    # Eval single episode
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    env.reset(seed=42)
    sg = SubGoal(
        target_type=TargetType.PIXEL_COORDS, target=(0.0, 0.0), primitive=Primitive.REACH,
        params={"p0": 0.5, "p1": 0.3}, termination=Termination(time_budget_s=5.0),
    )
    sg_flat = flatten_sub_goal(sg).numpy()
    limits = JointLimits(
        torque_max=tuple([50.0] * env.model.nu),
        position_min=tuple([-3.14] * env.model.nq),
        position_max=tuple([ 3.14] * env.model.nq),
        velocity_max=tuple([10.0] * env.model.nv),
    )
    watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
    controller.eval()

    print(f"Initial qpos: {env.data.qpos}")
    print(f"Target:       {env.target_xyz}")
    print(f"Initial EE:   {env._end_effector_xyz()}")
    print()

    for t in range(30):
        proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
        with torch.no_grad():
            action = controller.act(
                torch.from_numpy(proprio).unsqueeze(0),
                torch.from_numpy(sg_flat).unsqueeze(0),
                deterministic=True,
            ).squeeze(0).numpy()
        q = env.data.qpos
        v = env.data.qvel
        safe_action = watchdog.gate(action, q, v)
        obs, reward, terminated, truncated, _ = env.step(safe_action)
        ee = env._end_effector_xyz()
        dist = np.linalg.norm(ee - env.target_xyz)
        if t < 10 or t % 5 == 0:
            print(f"t={t:3d} qpos={env.data.qpos} action={action} ee={ee} dist={dist:.4f} term={terminated}")
        if terminated:
            print(f"\n>>> SUCCESS at t={t}, dist={dist:.4f}")
            break
        if truncated:
            print(f"\n>>> TRUNCATED at t={t}, dist={dist:.4f}")
            break
    env.close()


if __name__ == "__main__":
    main()