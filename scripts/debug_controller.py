"""Debug: see what the BC controller outputs for fresh state."""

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
from omnibrain.utils.reproducibility import seed_everything


def main():
    seed_everything(42)
    print("=== Debug: BC controller on fresh state ===\n")

    # Collect demos
    print("collecting 32 demos...")
    demos = collect_arm_demos(n_episodes=32, horizon=4, seed=42)
    print(f"  -> {len(demos)} tuples")

    # Inspect a demo
    d = demos[0]
    print(f"\nFirst demo tuple:")
    print(f"  proprio:       {d['proprio']}")
    print(f"  sub_goal_flat: {d['sub_goal_flat']}")
    print(f"  action:        {d['action']}")

    # Train controller
    proprio_dim = d["proprio"].shape[0]
    subgoal_dim = d["sub_goal_flat"].shape[0]
    action_dim = d["action"].shape[0]
    print(f"\nDims: proprio={proprio_dim} sub_goal={subgoal_dim} action={action_dim}")

    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim, hidden=64)

    # Quick train
    optim = torch.optim.AdamW(controller.parameters(), lr=3e-4)
    losses = []
    for step in range(200):
        batch_idx = np.random.choice(len(demos), 32)
        proprio = torch.from_numpy(np.stack([demos[i]["proprio"] for i in batch_idx]))
        sg = torch.from_numpy(np.stack([demos[i]["sub_goal_flat"] for i in batch_idx]))
        target = torch.from_numpy(np.stack([demos[i]["action"] for i in batch_idx]))
        optim.zero_grad()
        pred = controller(proprio, sg)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        optim.step()
        losses.append(float(loss.item()))
    print(f"\nTraining loss: first={losses[0]:.4f} last={losses[-1]:.4f}")

    # Test on demo's exact input
    print("\n=== Check controller output on demo[0] input ===")
    with torch.no_grad():
        pred = controller(
            torch.from_numpy(d["proprio"]).unsqueeze(0),
            torch.from_numpy(d["sub_goal_flat"]).unsqueeze(0),
        ).squeeze(0).numpy()
    print(f"  Expected action: {d['action']}")
    print(f"  Predicted:       {pred}")
    print(f"  Difference:      {d['action'] - pred}")

    # Test on a fresh env at zero state
    print("\n=== Test on fresh env, zero state ===")
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    env.reset(seed=42)
    print(f"  qpos:  {env.data.qpos}")
    print(f"  qvel:  {env.data.qvel}")
    sg = SubGoal(
        target_type=TargetType.PIXEL_COORDS,
        target=(0.0, 0.0),
        primitive=Primitive.REACH,
        params={"p0": 0.5, "p1": 0.3},
        termination=Termination(time_budget_s=5.0),
    )
    sg_flat = flatten_sub_goal(sg).numpy()
    proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
    print(f"  proprio: {proprio}")
    print(f"  sg_flat: {sg_flat}")
    with torch.no_grad():
        pred = controller(
            torch.from_numpy(proprio).unsqueeze(0),
            torch.from_numpy(sg_flat).unsqueeze(0),
        ).squeeze(0).numpy()
    print(f"  Predicted action: {pred}")

    # Compare to scripted
    from omnibrain.data.collect_demos import scripted_arm_policy
    scripted = scripted_arm_policy(env, np.array([0.5, 0.0, 0.3]))
    print(f"  Scripted action:  {scripted}")

    env.close()


if __name__ == "__main__":
    main()