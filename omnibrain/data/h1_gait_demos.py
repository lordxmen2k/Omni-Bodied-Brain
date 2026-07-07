"""H1 humanoid gait demos via periodic sine-wave reference.

For each leg joint:
    q_target = home_offset + amplitude * sin(2*pi*freq*t + phase)

Different phases for left vs right leg produce a walking gait.

Collects (proprio, sub_goal_flat, action=qpos_delta) tuples.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import mujoco


def collect_h1_gait_demos(
    n_episodes: int = 32,
    horizon: int = 100,
    seed: int = 0,
    amplitude: float = 0.3,
    frequency_hz: float = 0.5,
) -> list[dict]:
    """Collect H1 gait demos via periodic joint trajectories."""
    menagerie_paths = [
        Path.home() / "mujoco_menagerie" / "unitree_h1" / "h1.xml",
        Path("C:/mujoco_menagerie/unitree_h1/h1.xml"),
    ]
    model_path = None
    for p in menagerie_paths:
        if p.exists():
            model_path = str(p)
            break
    if model_path is None:
        raise FileNotFoundError("H1 Menagerie MJCF not found")

    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)

    # H1 has no keyframes; use the default qpos0 (standing pose, height ~1.06m)
    home_qpos = model.qpos0.copy()
    n_joints = model.nu

    # Identify leg joints (typically nq-3 are leg, but Menagerie naming varies)
    # Use all joints; legs have lower indices, arms higher
    demos = []

    for ep in range(n_episodes):
        # Reset to home
        data.qpos[:] = home_qpos
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        # Per-episode phase offsets for gait variety
        phase_offsets = rng.uniform(0, 2 * np.pi, size=n_joints)
        amp_jitter = amplitude * rng.uniform(0.5, 1.0)

        # Sub-goal: walk forward 1m (matches env reward target)
        sg_flat = np.zeros(10, dtype=np.float32)
        sg_flat[0] = 4.0  # primitive NAVIGATE
        sg_flat[1] = 1.0  # target_type OBJECT_CLASS
        sg_flat[2] = 1.0   # target x
        sg_flat[3] = 0.0
        sg_flat[4] = 0.0
        sg_flat[8] = 5.0 / 10.0
        sg_flat[9] = 0.5

        for t in range(horizon):
            # Compute periodic joint targets
            q_target = home_qpos.copy()
            for j in range(n_joints):
                phase = 2 * np.pi * frequency_hz * (t / 50.0) + phase_offsets[j]
                q_target[j] = home_qpos[j] + amp_jitter * np.sin(phase)

            q_before = data.qpos.copy()
            v_before = data.qvel.copy()
            # Direct integration (kinematic)
            dq = q_target - data.qpos
            data.qpos[:] = q_target
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            # Clip to joint limits (the sine wave may overshoot)
            for j in range(model.njnt):
                lo, hi = model.jnt_range[j]
                if hi > lo:
                    data.qpos[j] = float(np.clip(data.qpos[j], lo, hi))

            # Action = delta qpos
            dq_actual = (data.qpos - q_before)[:n_joints].astype(np.float32)
            proprio = np.concatenate([q_before[:model.nq], v_before[:model.nv]]).astype(np.float32)

            demos.append({
                "proprio": proprio,
                "sub_goal_flat": sg_flat,
                "action": dq_actual,
            })

    return demos


if __name__ == "__main__":
    demos = collect_h1_gait_demos(n_episodes=4, horizon=50, seed=0)
    print(f"Collected {len(demos)} tuples")
    print(f"First tuple:")
    d = demos[0]
    print(f"  proprio shape: {d['proprio'].shape}")
    print(f"  action shape: {d['action'].shape}")
    print(f"  sub_goal_flat[2:5]: {d['sub_goal_flat'][2:5]}")
    print(f"  action: {d['action'][:5]}")