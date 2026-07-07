"""BC convergence eval: prove the low-level stack can actually learn reach.

Trains a controller via behavior cloning on scripted demos, then runs N
evaluation episodes and reports success rate.

Run: python -m omnibrain.low_level.eval_bc_convergence --train-steps 500 --eval-episodes 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from omnibrain.data.collect_demos import collect_arm_demos
from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.evaluation.metrics import reach_success
from omnibrain.high_level.decoder_head import flatten_sub_goal
from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)
from omnibrain.low_level.controller import LowLevelController
from omnibrain.low_level.train_bc import DemoDataset, _collate
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


def train_controller(demos, proprio_dim, subgoal_dim, action_dim, steps=500, lr=3e-4, device="cpu", first_step_only=True):
    """Train the low-level controller on (proprio, sub_goal, action) tuples.

    `first_step_only=True` uses only the first step of each demo (where qpos=0),
    which makes the BC task a clean "given target, output IK" mapping. Better
    generalization in our tests.
    """
    if first_step_only:
        # Each demo starts at qpos=0; take only the first tuple per demo
        # Demos were collected with horizon=4, n_episodes=n_demos//4+1
        # Each episode has horizon steps; we take the first step of each.
        n_episodes = len(demos) // 4
        filtered = [demos[i * 4] for i in range(n_episodes) if i * 4 < len(demos)]
        demos = filtered
    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim, hidden=256).to(device)
    optim = torch.optim.AdamW(controller.parameters(), lr=lr)
    loader = DataLoader(DemoDataset(demos), batch_size=32, shuffle=True, collate_fn=_collate)
    controller.train()
    losses = []
    step = 0
    while step < steps:
        for batch in loader:
            optim.zero_grad()
            pred = controller(batch["proprio"].to(device), batch["sub_goal_flat"].to(device))
            loss = torch.nn.functional.mse_loss(pred, batch["action"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(controller.parameters(), 1.0)
            optim.step()
            losses.append(float(loss.item()))
            step += 1
            if step >= steps:
                break
    return controller, float(np.mean(losses[-50:]))


def eval_controller(controller, n_episodes=20, seed=0, use_oracle=False, ctrl_repeat=10):
    """Run N episodes with the trained controller. Return success rate.

    `ctrl_repeat` is how many sim steps each controller output is reused for.
    Per spec §3.2, the low-level controller runs at 100-1000 Hz while the
    high-level emits sub-goals at 1-10 Hz. We approximate this by recomputing
    the action every `ctrl_repeat` steps.

    Uses force_fallback=True so the env action dim matches what the controller
    was trained on (2-link fallback, 2 actuators).

    `use_oracle=True` runs the scripted IK policy directly (no learned controller)
    to establish an upper bound on what the env allows.
    """
    from omnibrain.data.collect_demos import scripted_arm_policy

    successes = 0
    final_distances = []
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        target = np.array([rng.uniform(0.3, 0.7), 0.0, rng.uniform(0.1, 0.4)])
        env = FrankaReachEnv(target_xyz=tuple(target), force_fallback=True)
        env.reset(seed=int(rng.integers(0, 1_000_000)))
        sg = SubGoal(
            target_type=TargetType.PIXEL_COORDS,
            target=(0.0, 0.0),
            primitive=Primitive.REACH,
            params={"p0": float(target[0]), "p1": float(target[2])},
            termination=Termination(time_budget_s=5.0),
        )
        sg_flat = flatten_sub_goal(sg).numpy()
        limits = JointLimits(
            torque_max=tuple([50.0] * env.model.nu),
            position_min=tuple([-3.14] * env.model.nq),
            position_max=tuple([ 3.14] * env.model.nq),
            velocity_max=tuple([10.0] * env.model.nv),
        )
        watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
        if not use_oracle:
            controller.eval()
        success = False
        cached_action = None
        for t in range(env._max_episode_steps):
            if t % ctrl_repeat == 0 or cached_action is None:
                if use_oracle:
                    cached_action = scripted_arm_policy(env, target)
                else:
                    proprio = np.concatenate([env.data.qpos, env.data.qvel]).astype(np.float32)
                    with torch.no_grad():
                        cached_action = controller(
                            torch.from_numpy(proprio).unsqueeze(0),
                            torch.from_numpy(sg_flat).unsqueeze(0),
                        ).squeeze(0).numpy()
            q = env.data.qpos
            v = env.data.qvel
            safe_action = watchdog.gate(cached_action, q, v)
            obs, reward, terminated, truncated, _ = env.step(safe_action)
            if terminated:
                success = True
                break
            if truncated:
                break
        ee = env._end_effector_xyz()
        dist = float(np.linalg.norm(ee - target))
        final_distances.append(dist)
        if success:
            successes += 1
        env.close()
    return successes / max(n_episodes, 1), float(np.mean(final_distances)), final_distances


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-demos", type=int, default=64)
    parser.add_argument("--train-steps", type=int, default=500)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ctrl-repeat", type=int, default=10,
                        help="How many sim steps each controller output is reused for (spec §3.2)")
    args = parser.parse_args()

    logger = setup_logging(run_name="bc_convergence")
    seed_everything(args.seed)

    logger.info("Phase 1: collecting %d synthetic demos (force_fallback=True)...", args.n_demos)
    demos = collect_arm_demos(
        n_episodes=args.n_demos // 4 + 1,
        horizon=4,
        seed=args.seed,
        force_fallback=True,
    )
    logger.info("collected %d tuples", len(demos))

    proprio_dim = demos[0]["proprio"].shape[0]
    subgoal_dim = demos[0]["sub_goal_flat"].shape[0]
    action_dim = demos[0]["action"].shape[0]

    logger.info("Phase 2: BC training for %d steps (first_step_only=True)...", args.train_steps)
    controller, final_loss = train_controller(
        demos, proprio_dim, subgoal_dim, action_dim, args.train_steps, args.lr, first_step_only=True
    )
    logger.info("BC training done. final loss=%.4f (using %d first-step demos)", final_loss, len(demos) // 4)

    logger.info("Phase 3: evaluating on %d episodes (ctrl_repeat=%d)...", args.eval_episodes, args.ctrl_repeat)
    success_rate, mean_dist, distances = eval_controller(controller, args.eval_episodes, seed=args.seed, ctrl_repeat=args.ctrl_repeat)
    logger.info("BC success rate: %.2f%% (%d/%d)", success_rate * 100, int(success_rate * args.eval_episodes), args.eval_episodes)
    logger.info("BC mean final EE distance: %.4f m", mean_dist)

    # Oracle (scripted IK) baseline: same episodes, same seeds, scripted policy
    logger.info("Phase 4: oracle IK baseline on same %d episodes...", args.eval_episodes)
    oracle_rate, oracle_dist, _ = eval_controller(controller, args.eval_episodes, seed=args.seed, use_oracle=True, ctrl_repeat=args.ctrl_repeat)
    logger.info("Oracle success rate: %.2f%%", oracle_rate * 100)
    logger.info("Oracle mean distance: %.4f m", oracle_dist)

    print("\n=== BC Convergence Report ===")
    print(f"Demos collected:        {len(demos)}")
    print(f"Training steps:         {args.train_steps}")
    print(f"Final BC loss:          {final_loss:.4f}")
    print(f"Eval episodes:          {args.eval_episodes}")
    print(f"--- BC controller ---")
    print(f"  Success rate:         {success_rate * 100:.1f}%")
    print(f"  Mean EE dist (m):     {mean_dist:.4f}")
    print(f"  Min dist (m):         {min(distances):.4f}")
    print(f"--- Oracle IK baseline ---")
    print(f"  Success rate:         {oracle_rate * 100:.1f}%")
    print(f"  Mean EE dist (m):     {oracle_dist:.4f}")
    print(f"BC / Oracle ratio:      {(success_rate / max(oracle_rate, 1e-6)) * 100:.1f}%")
    if success_rate >= 0.5 * oracle_rate and oracle_rate > 0.5:
        print("\n✓ PASS: BC achieves >=50% of oracle success on reach.")
    elif success_rate >= 0.2 * oracle_rate and oracle_rate > 0.5:
        print("\n~ PARTIAL: BC learns but is below oracle. SAC fine-tune would help.")
    else:
        print("\n✗ FAIL: BC controller not learning reach task effectively.")


if __name__ == "__main__":
    main()