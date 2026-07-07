"""H1 humanoid locomotion BC trainer + eval.

Trains BC controller on sine-wave gait demos for Menagerie H1 (19-DOF),
then evaluates on the real H1 walk env. Target: walk forward.

Run: python -m omnibrain.low_level.train_eval_h1_real --n-episodes 64 --steps 3000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from omnibrain.data.h1_gait_demos import collect_h1_gait_demos
from omnibrain.environments.humanoid_env import HumanoidWalkEnv
from omnibrain.low_level.controller import LowLevelController
from omnibrain.low_level.train_bc import DemoDataset, _collate
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


def train_controller(demos, proprio_dim, subgoal_dim, action_dim, steps=3000, lr=3e-4, hidden=512, dropout=0.1, weight_decay=1e-4):
    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim, hidden=hidden, dropout=dropout)
    optim = torch.optim.AdamW(controller.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(DemoDataset(demos), batch_size=32, shuffle=True, collate_fn=_collate)
    controller.train()
    losses = []
    step = 0
    t0 = time.time()
    while step < steps:
        for batch in loader:
            optim.zero_grad()
            pred = controller(batch["proprio"], batch["sub_goal_flat"])
            loss = torch.nn.functional.mse_loss(pred, batch["action"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
            optim.step()
            losses.append(float(loss.item()))
            step += 1
            if step >= steps:
                break
    return controller, float(np.mean(losses[-100:])), time.time() - t0


def eval_h1_locomotion(controller, n_episodes=20, seed=42, max_steps=500):
    """Evaluate H1 walk-forward. Success = torso x >= target_distance."""
    successes = 0
    forward_distances = []
    rng = np.random.default_rng(seed)
    target_distance = 1.0  # meters
    for ep in range(n_episodes):
        env = HumanoidWalkEnv(target_distance=target_distance)
        env.reset(seed=int(rng.integers(0, 1_000_000)))
        # Use default home pose (no keyframe for H1)
        env.data.qpos[:] = env.model.qpos0
        env.data.qvel[:] = 0.0
        import mujoco as _mj
        _mj.mj_forward(env.model, env.data)

        limits = JointLimits(
            torque_max=tuple([80.0] * env.model.nu),
            position_min=tuple(env.model.jnt_range[:, 0]),
            position_max=tuple(env.model.jnt_range[:, 1]),
            velocity_max=tuple([5.0] * env.model.nv),
        )
        watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
        controller.eval()

        # Sub-goal: walk forward (NAVIGATE primitive, target = (target_distance, 0, 0))
        sg_flat = np.zeros(10, dtype=np.float32)
        sg_flat[0] = 4.0  # NAVIGATE
        sg_flat[1] = 1.0  # OBJECT_CLASS
        sg_flat[2] = float(target_distance)
        sg_flat[3] = 0.0
        sg_flat[4] = 0.0
        sg_flat[8] = 5.0 / 10.0
        sg_flat[9] = 0.5

        cached_action = None
        ctrl_repeat = 5
        for t in range(max_steps):
            if t % ctrl_repeat == 0 or cached_action is None:
                proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
                with torch.no_grad():
                    cached_action = controller(
                        torch.from_numpy(proprio).unsqueeze(0),
                        torch.from_numpy(sg_flat).unsqueeze(0),
                    ).squeeze(0).numpy()
            q = env.data.qpos
            v = env.data.qvel
            safe_action = watchdog.gate(cached_action, q, v)
            # Apply via direct qpos integration (kinematic mode). Safe_action
            # is the joint-velocity command; we add it to the controlled-joint
            # slice of qpos directly.
            nu = env.model.nu
            nv = env.model.nv
            nq = env.model.nq
            qpos_ctrl_start = nq - nu
            env.data.qpos[qpos_ctrl_start:] += safe_action
            # Clip controlled joints to limits
            for j in range(qpos_ctrl_start, env.model.njnt):
                lo, hi = env.model.jnt_range[j]
                if hi > lo:
                    env.data.qpos[j] = float(np.clip(env.data.qpos[j], lo, hi))
            env.data.qvel[:] = 0.0
            _mj.mj_forward(env.model, env.data)
            env._step_count += 1

            torso_x = float(env.data.xpos[1][0])
            if torso_x >= target_distance:
                break
            if env._step_count >= env._max_episode_steps:
                break

        torso_x_final = float(env.data.xpos[1][0])
        forward_distances.append(torso_x_final)
        if torso_x_final >= target_distance:
            successes += 1
        env.close()
    return successes / max(n_episodes, 1), float(np.mean(forward_distances)), forward_distances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-out", type=str, default="checkpoints/low_level_bc_h1_real.pt")
    args = parser.parse_args()

    logger = setup_logging(run_name="h1_real_bc")
    seed_everything(args.seed)

    logger.info("Collecting %d H1 gait demos...", args.n_episodes)
    t0 = time.time()
    demos = collect_h1_gait_demos(
        n_episodes=args.n_episodes,
        horizon=args.horizon,
        seed=args.seed,
    )
    logger.info("Collected %d tuples in %.1fs", len(demos), time.time() - t0)

    proprio_dim = demos[0]["proprio"].shape[0]
    subgoal_dim = demos[0]["sub_goal_flat"].shape[0]
    action_dim = demos[0]["action"].shape[0]
    logger.info("Dims: proprio=%d sub_goal=%d action=%d", proprio_dim, subgoal_dim, action_dim)

    logger.info("Training BC for %d steps (hidden=%d)...", args.steps, args.hidden)
    controller, final_loss, train_time = train_controller(
        demos, proprio_dim, subgoal_dim, action_dim, args.steps, args.lr, args.hidden
    )
    logger.info("BC training done in %.1fs. final loss=%.4f", train_time, final_loss)

    logger.info("Evaluating on %d H1 walk episodes...", args.eval_episodes)
    eval_t0 = time.time()
    success_rate, mean_dist, distances = eval_h1_locomotion(
        controller, args.eval_episodes, seed=args.seed
    )
    eval_time = time.time() - eval_t0
    logger.info("Eval done in %.1fs", eval_time)

    logger.info("Success rate: %.2f%% (%d/%d)", success_rate * 100, int(success_rate * args.eval_episodes), args.eval_episodes)
    logger.info("Mean forward distance: %.4f m", mean_dist)
    logger.info("Min/Max: %.4f / %.4f", min(distances), max(distances))

    print("\n=== H1 Locomotion BC Report ===")
    print(f"Demos collected:        {len(demos)}")
    print(f"Training steps:         {args.steps}")
    print(f"BC final loss:          {final_loss:.4f}")
    print(f"Eval episodes:          {args.eval_episodes}")
    print(f"Walk-forward success:   {success_rate * 100:.1f}%")
    print(f"Mean forward dist (m):  {mean_dist:.4f}")
    print(f"Min dist (m):           {min(distances):.4f}")
    print(f"Max dist (m):           {max(distances):.4f}")
    if success_rate >= 0.5:
        print("\n*** PASS: H1 BC achieves >=50% walk-forward success. ***")
    elif mean_dist > 0.3:
        print("\n~ PARTIAL: H1 walked forward but rarely reached target.")
    else:
        print("\n- LOW: H1 didn't move meaningfully.")

    if args.ckpt_out:
        Path(args.ckpt_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "controller": controller.state_dict(),
            "proprio_dim": proprio_dim,
            "subgoal_dim": subgoal_dim,
            "action_dim": action_dim,
            "body": "unitree_h1_real",
            "success_rate": success_rate,
        }, args.ckpt_out)
        logger.info("checkpoint saved: %s", args.ckpt_out)


if __name__ == "__main__":
    main()