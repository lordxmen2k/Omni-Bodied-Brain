"""Franka-specific demos using numerical inverse kinematics (Jacobian pseudoinverse).

For the Menagerie Franka FR3 (7-DOF), the analytic IK is complex. We use
the well-known damped least squares (DLS) Jacobian pseudoinverse method:

    dq = J^T (J J^T + λ²I)^-1 dx

where:
    J is the end-effector Jacobian (3 x n_joints)
    dx is the desired end-effector velocity
    dq is the resulting joint velocity
    λ is the damping factor (singularity robustness)

This works for any robot model — no IK derivation needed. It converges to
the target end-effector pose iteratively.

Demos collected: randomize initial joint config, plan a trajectory to a
random end-effector target, execute it step-by-step, record
(proprio, sub_goal, action) tuples.
"""

from __future__ import annotations

import numpy as np
import mujoco


class FrankaIKPolicy:
    """Damped least squares IK controller for any MuJoCo model.

    Tracks a 3D end-effector position target. Joint velocity computed via
    damped Jacobian pseudoinverse.
    """

    def __init__(self, model, ee_site_name: str = "ee", damping: float = 0.05,
                 max_step: float = 0.5, gain: float = 1.0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        if self.ee_site_id < 0:
            # Fallback: use the last body
            self.ee_site_id = -1
        self.damping = damping
        self.max_step = max_step
        self.gain = gain
        self._jac = np.zeros((3, model.nv))
        self._jac_pos = np.zeros((3, model.nv))

    def reset(self, qpos: np.ndarray | None = None):
        if qpos is not None:
            self.data.qpos[:] = qpos
            self.data.qvel[:] = 0.0
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def ee_pos(self) -> np.ndarray:
        if self.ee_site_id >= 0:
            return self.data.site_xpos[self.ee_site_id].copy()
        return self.data.xpos[-1].copy()

    def step_to_target(self, target_xyz: np.ndarray, max_delta: float = 0.02) -> bool:
        """Take one DLS step toward target_xyz. Returns True if reached."""
        cur = self.ee_pos()
        err = target_xyz - cur
        dist = float(np.linalg.norm(err))
        if dist < max_delta:
            return True
        # Direction toward target (clipped step length)
        direction = err / max(dist, 1e-6)
        dx = direction * min(dist, self.max_step) * self.gain
        # Compute body Jacobian for the EE site
        if self.ee_site_id >= 0:
            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.ee_site_id)
        else:
            jac_pos = np.zeros((3, self.model.nv))
            jac_rot = np.zeros((3, self.model.nv))
            mujoco.mj_jacBody(self.model, self.data, jac_pos, jac_rot, self.model.nbody - 1)
        # Damped least squares: dq = J^T (J J^T + λ²I)^-1 dx
        JJt = jac_pos @ jac_pos.T  # (3, 3)
        damping_matrix = (self.damping ** 2) * np.eye(3)
        try:
            inv = np.linalg.solve(JJt + damping_matrix, dx)
        except np.linalg.LinAlgError:
            return False
        dq = jac_pos.T @ inv  # (nv,)
        # Apply
        self.data.qvel[:] = dq
        mujoco.mj_integratePos(self.model, self.data.qpos, dq, 1.0)
        # Clamp to joint limits
        for j in range(self.model.njnt):
            lo, hi = self.model.jnt_range[j]
            if hi > lo:
                self.data.qpos[j] = float(np.clip(self.data.qpos[j], lo, hi))
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return False


def collect_franka_demos(
    model_path: str = None,
    n_episodes: int = 64,
    horizon: int = 60,
    seed: int = 0,
    n_joints_action: int = 7,
    initial_keyframe: int = 0,
    perturb_initial: bool = True,
    perturb_scale: float = 0.1,
) -> list[dict]:
    """Collect (proprio, sub_goal_flat, action) demos using numerical IK.

    For each episode:
        1. Reset to model's keyframe (with optional small perturbation)
        2. Pick a random reachable target EE position
        3. Use DLS IK to plan joint trajectory
        4. Record (proprio, sub_goal_flat, action) at each step

    The action here is the joint velocity command (delta qpos) that the IK
    computed. This is the "teacher action" the BC controller will learn to
    imitate.
    """
    if model_path is None:
        from pathlib import Path
        menagerie_paths = [
            Path.home() / "mujoco_menagerie" / "franka_fr3" / "fr3.xml",
            Path("C:/mujoco_menagerie/franka_fr3/fr3.xml"),
        ]
        for p in menagerie_paths:
            if p.exists():
                model_path = str(p)
                break
        if model_path is None:
            raise FileNotFoundError("Could not find Franka Menagerie MJCF")

    model = mujoco.MjModel.from_xml_path(model_path)
    ik = FrankaIKPolicy(model, damping=0.05, max_step=0.3)
    rng = np.random.default_rng(seed)

    demos: list[dict] = []
    for ep in range(n_episodes):
        # Reset to keyframe, with optional random perturbation
        if perturb_initial:
            q0 = model.key_qpos[initial_keyframe].copy()
            q0 += rng.uniform(-perturb_scale, perturb_scale, size=q0.shape)
            # Clamp to joint limits
            for j in range(model.njnt):
                lo, hi = model.jnt_range[j]
                if hi > lo:
                    q0[j] = float(np.clip(q0[j], lo, hi))
            ik.reset(qpos=q0)
        else:
            ik.reset(qpos=model.key_qpos[initial_keyframe].copy())

        cur_ee = ik.ee_pos()
        # Random target within ±0.3m of current EE
        target = cur_ee + rng.uniform(-0.3, 0.3, size=3)
        target[2] = max(target[2], 0.1)

        sg_flat = np.zeros(10, dtype=np.float32)
        sg_flat[0] = 1.0  # primitive REACH
        sg_flat[1] = 1.0  # target_type OBJECT_CLASS
        sg_flat[2] = float(target[0])
        sg_flat[3] = float(target[1])
        sg_flat[4] = float(target[2])
        sg_flat[8] = 5.0 / 10.0
        sg_flat[9] = 0.5

        for t in range(horizon):
            q_before = ik.data.qpos.copy()
            v_before = ik.data.qvel.copy()
            reached = ik.step_to_target(target, max_delta=0.02)
            q_after = ik.data.qpos.copy()

            dq = (q_after - q_before).astype(np.float32)[:n_joints_action]
            proprio = np.concatenate([q_before, v_before]).astype(np.float32)

            demos.append({
                "proprio": proprio,
                "sub_goal_flat": sg_flat,
                "action": dq,
            })

            if reached:
                break

    return demos


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

    print("Collecting Franka demos via numerical IK...")
    demos = collect_franka_demos(n_episodes=4, horizon=40, seed=0)
    print(f"Collected {len(demos)} tuples")
    print(f"First tuple:")
    print(f"  proprio[:7]: {demos[0]['proprio'][:7]}")
    print(f"  sub_goal_flat[2:5]: {demos[0]['sub_goal_flat'][2:5]}")
    print(f"  action: {demos[0]['action']}")