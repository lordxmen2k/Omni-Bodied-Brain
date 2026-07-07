"""Pre-compute a Franka pick-and-place joint trajectory via IK.

Saves two .npy files used by the dashboard viewer:
  - franka_pnp_qpos.npy : shape (T, 7) — joint positions at each step
  - franka_pnp_ball.npy : shape (T, 3) — ball (mocap) world position

Waypoints (EE positions in world frame):
  0. home:        (0.40, 0.00, 0.50)  — arm tucked up
  1. approach_ball: (0.50, 0.00, 0.30) — above the ball
  2. at_ball:     (0.50, 0.00, 0.09)  — at the ball (gripper lowered)
  3. lift:        (0.50, 0.00, 0.30)  — lifted after grasp
  4. above_bucket:(0.40, -0.55, 0.30) — over the bucket
  5. into_bucket: (0.40, -0.55, 0.20) — lowered into the bucket
  6. release:     (0.40, -0.55, 0.30) — lifted again
  7. home:        (0.40, 0.00, 0.50)  — back to start

Ball is at the EE position during grasp, transport, and release; sits on the
table otherwise.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import mujoco

MENAGERIE = Path.home() / "mujoco_menagerie" / "franka_fr3" / "fr3.xml"
if not MENAGERIE.exists():
    MENAGERIE = Path("C:/Users/netge/mujoco_menagerie/franka_fr3/fr3.xml")

HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

EE_WAYPOINTS = np.array([
    [0.40,  0.00, 0.50],  # home
    [0.50,  0.00, 0.30],  # approach_ball
    [0.50,  0.00, 0.09],  # at_ball
    [0.50,  0.00, 0.30],  # lift
    [0.40, -0.55, 0.30],  # above_bucket
    [0.40, -0.55, 0.20],  # into_bucket
    [0.40, -0.55, 0.30],  # release
    [0.40,  0.00, 0.50],  # home
], dtype=np.float64)

BALL_ON_TABLE = np.array([0.50, 0.00, 0.045])  # resting position (sphere on table)
BALL_INTO_BUCKET = np.array([0.40, -0.55, 0.10])  # after release


def ik_solve(model, data, target_xyz, q_init, n_iters=200, damping=0.05, tol=1e-3):
    """Damped least-squares IK for a site pose. Returns (q, success)."""
    q = q_init.copy()
    data.qpos[:7] = q
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id < 0:
        return q, False
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    for it in range(n_iters):
        ee = data.site_xpos[site_id]
        err = target_xyz - ee
        if float(np.linalg.norm(err)) < tol:
            return q, True
        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
        JJt = jac_pos @ jac_pos.T + damping * np.eye(3)
        dq = jac_pos.T @ np.linalg.solve(JJt, err) * 0.5
        q = q + dq[:7]
        for i in range(7):
            lo, hi = model.jnt_range[i, 0], model.jnt_range[i, 1]
            q[i] = float(np.clip(q[i], lo, hi))
        data.qpos[:7] = q
        mujoco.mj_forward(model, data)
    return q, float(np.linalg.norm(data.site_xpos[site_id] - target_xyz)) < 0.01


def main():
    model = mujoco.MjModel.from_xml_path(str(MENAGERIE))
    data = mujoco.MjData(model)
    # Initialize at home
    data.qpos[:7] = HOME_QPOS
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    home_ee = data.site_xpos[site_id].copy()
    print(f"home EE = {home_ee}", flush=True)

    # Solve IK for each waypoint, starting from the previous solution.
    # Skip wp[0] (home) since HOME_QPOS is already in qpts[0].
    qpts = [HOME_QPOS.copy()]
    for i in range(1, len(EE_WAYPOINTS)):
        wp = EE_WAYPOINTS[i]
        q_sol, ok = ik_solve(model, data, wp, qpts[-1], n_iters=400, damping=0.05)
        data.qpos[:7] = q_sol
        mujoco.mj_forward(model, data)
        final_ee = data.site_xpos[site_id].copy()
        err = float(np.linalg.norm(final_ee - wp))
        print(f"  wp {i}: target={wp} solved_err={err:.4f}m ok={ok}", flush=True)
        qpts.append(q_sol)

    # Interpolate: between consecutive waypoints, N steps
    STEPS_PER_SEG = 25
    total_steps = (len(qpts) - 1) * STEPS_PER_SEG
    qpos_traj = np.zeros((total_steps, 7))
    ball_traj = np.zeros((total_steps, 3))

    for seg in range(len(qpts) - 1):
        q_a, q_b = qpts[seg], qpts[seg + 1]
        # Ball position over this segment
        # Seg 0 (home→approach_ball): ball on table
        # Seg 1 (approach_ball→at_ball): ball at EE
        # Seg 2 (at_ball→lift): ball at EE
        # Seg 3 (lift→above_bucket): ball at EE
        # Seg 4 (above_bucket→into_bucket): ball at EE
        # Seg 5 (into_bucket→release): ball at EE
        # Seg 6 (release→home): ball into bucket
        ball_a = EE_WAYPOINTS[seg] if seg != 0 else BALL_ON_TABLE
        ball_b = EE_WAYPOINTS[seg + 1] if seg != 6 else BALL_INTO_BUCKET
        # Special: at seg 0 (home→approach_ball), ball is on table, not at EE
        if seg == 0:
            ball_a = BALL_ON_TABLE
            ball_b = BALL_ON_TABLE  # ball stays on table until EE reaches above
        # Special: at seg 6 (release→home), ball dropped into bucket
        if seg == 6:
            ball_a = BALL_INTO_BUCKET
            ball_b = BALL_INTO_BUCKET
        for s in range(STEPS_PER_SEG):
            u = s / STEPS_PER_SEG
            u_eased = 0.5 - 0.5 * np.cos(np.pi * u)  # smoothstep
            idx = seg * STEPS_PER_SEG + s
            qpos_traj[idx] = q_a * (1 - u_eased) + q_b * u_eased
            ball_traj[idx] = ball_a * (1 - u_eased) + ball_b * u_eased

    out_dir = Path(__file__).resolve().parent.parent / "omnibrain" / "dashboard" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "franka_pnp_qpos.npy", qpos_traj)
    np.save(out_dir / "franka_pnp_ball.npy", ball_traj)
    print(f"saved {total_steps} steps to {out_dir}", flush=True)
    print(f"qpos_traj shape: {qpos_traj.shape}", flush=True)
    print(f"ball_traj shape: {ball_traj.shape}", flush=True)


if __name__ == "__main__":
    main()
