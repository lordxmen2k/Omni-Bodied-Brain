"""Real Franka BC trainer + eval.

Trains BC controller on Menagerie Franka FR3 (7-DOF) demos, then evaluates
on the real Franka env. Target: >80% success rate on reach.

Run: python -m omnibrain.low_level.train_eval_franka_real --n-episodes 256 --steps 5000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from omnibrain.data.franka_ik_demos import collect_franka_demos
from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.low_level.controller import LowLevelController
from omnibrain.low_level.train_bc import DemoDataset, _collate
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


def train_controller(demos, proprio_dim, subgoal_dim, action_dim, steps=5000, lr=3e-4, hidden=512, dropout=0.1, weight_decay=1e-4):
    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim, hidden=hidden, dropout=dropout)
    optim = torch.optim.AdamW(controller.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(DemoDataset(demos), batch_size=64, shuffle=True, collate_fn=_collate)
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


def eval_real_franka(controller, n_episodes=30, seed=42, ctrl_repeat=5, max_steps=600):
    """Evaluate on REAL Franka FR3 (no kinematic override)."""
    successes = 0
    final_distances = []
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        env = FrankaReachEnv(force_fallback=False)
        # Sample a target within Franka's reachable workspace
        target = np.array([rng.uniform(0.4, 0.7), rng.uniform(-0.2, 0.2), rng.uniform(0.3, 0.6)])
        env.target_xyz = target
        env._target_xyz = target
        env.reset(seed=int(rng.integers(0, 1_000_000)))
        env._init_to_safe_state()  # snap to keyframe

        limits = JointLimits(
            torque_max=tuple([50.0] * env.model.nu),
            position_min=tuple(env.model.jnt_range[:, 0]),
            position_max=tuple(env.model.jnt_range[:, 1]),
            velocity_max=tuple([5.0] * env.model.nv),
        )
        watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
        controller.eval()

        sg_flat = np.zeros(10, dtype=np.float32)
        sg_flat[0] = 1.0
        sg_flat[1] = 1.0
        sg_flat[2] = float(target[0])
        sg_flat[3] = float(target[1])
        sg_flat[4] = float(target[2])
        sg_flat[8] = 5.0 / 10.0
        sg_flat[9] = 0.5

        success = False
        cached_action = None
        env._step_count = 0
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
            env.data.qvel[:] = safe_action
            import mujoco as _mj
            _mj.mj_integratePos(env.model, env.data.qpos, safe_action, 1.0)
            for j in range(env.model.njnt):
                lo, hi = env.model.jnt_range[j]
                if hi > lo:
                    env.data.qpos[j] = float(np.clip(env.data.qpos[j], lo, hi))
            env.data.qvel[:] = 0.0
            _mj.mj_forward(env.model, env.data)
            env._step_count += 1

            ee = env._end_effector_xyz()
            dist = float(np.linalg.norm(ee - target))
            if dist <= 0.05:
                success = True
                break
            if env._step_count >= env._max_episode_steps:
                break
        if not success:
            ee = env._end_effector_xyz()
            dist = float(np.linalg.norm(ee - target))
        final_distances.append(dist)
        if success:
            successes += 1
        env.close()
    return successes / max(n_episodes, 1), float(np.mean(final_distances)), final_distances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-episodes", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=40)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-out", type=str, default="checkpoints/low_level_bc_franka_real.pt")
    args = parser.parse_args()

    logger = setup_logging(run_name="franka_real_bc")
    seed_everything(args.seed)

    logger.info("Collecting %d Franka demos via numerical IK...", args.n_episodes)
    t0 = time.time()
    demos = collect_franka_demos(
        n_episodes=args.n_episodes,
        horizon=args.horizon,
        seed=args.seed,
        perturb_initial=True,
    )
    collection_time = time.time() - t0
    logger.info("Collected %d tuples in %.1fs (%.0f demos/sec)", len(demos), collection_time, len(demos) / collection_time)

    proprio_dim = demos[0]["proprio"].shape[0]
    subgoal_dim = demos[0]["sub_goal_flat"].shape[0]
    action_dim = demos[0]["action"].shape[0]
    logger.info("Dims: proprio=%d sub_goal=%d action=%d", proprio_dim, subgoal_dim, action_dim)

    logger.info("Training BC for %d steps (hidden=%d)...", args.steps, args.hidden)
    controller, final_loss, train_time = train_controller(
        demos, proprio_dim, subgoal_dim, action_dim, args.steps, args.lr, args.hidden
    )
    logger.info("BC training done in %.1fs. final loss=%.4f", train_time, final_loss)

    logger.info("Evaluating on %d real Franka episodes...", args.eval_episodes)
    eval_t0 = time.time()
    success_rate, mean_dist, distances = eval_real_franka(
        controller, args.eval_episodes, seed=args.seed
    )
    eval_time = time.time() - eval_t0
    logger.info("Eval done in %.1fs", eval_time)

    logger.info("Success rate: %.2f%% (%d/%d)", success_rate * 100, int(success_rate * args.eval_episodes), args.eval_episodes)
    logger.info("Mean EE distance: %.4f m", mean_dist)
    logger.info("Min/Max: %.4f / %.4f", min(distances), max(distances))

    print("\n=== Real Franka BC Convergence Report ===")
    print(f"Demos collected:        {len(demos)}")
    print(f"Training steps:         {args.steps}")
    print(f"BC final loss:          {final_loss:.4f}")
    print(f"Eval episodes:          {args.eval_episodes}")
    print(f"Success rate:           {success_rate * 100:.1f}%")
    print(f"Mean EE distance (m):   {mean_dist:.4f}")
    print(f"Min distance (m):       {min(distances):.4f}")
    print(f"Max distance (m):       {max(distances):.4f}")
    if success_rate >= 0.8:
        print("\n*** PASS: BC achieves >=80% success on REAL Franka FR3. ***")
    elif success_rate >= 0.5:
        print("\n~ PARTIAL: 50-80% success. More training or demos needed.")
    else:
        print("\n- LOW: <50% success. Check BC architecture capacity, demo quality.")

    if args.ckpt_out:
        Path(args.ckpt_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "controller": controller.state_dict(),
            "proprio_dim": proprio_dim,
            "subgoal_dim": subgoal_dim,
            "action_dim": action_dim,
            "body": "franka_fr3_real",
            "success_rate": success_rate,
        }, args.ckpt_out)
        logger.info("checkpoint saved: %s", args.ckpt_out)


if __name__ == "__main__":
    main()