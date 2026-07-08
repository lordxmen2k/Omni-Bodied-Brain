"""Per-body animation functions for the dashboard viewer.

Each function takes (model, data, t) and sets data.qpos + data.mocap_pos to
animate the robot through a pick-and-place cycle:

  Phase 1: idle (at start position, ball on floor in front of robot)
  Phase 2: approach (robot moves toward ball, body part lowers)
  Phase 3: grasp (ball snaps to grasp point: hand, both hands, or mouth)
  Phase 4: transport (ball moves with the robot toward the bucket)
  Phase 5: place (ball drops into bucket)
  Phase 6: return (robot goes back to start)

Grasp point per body (per user spec):
  - Franka:          one arm   -> EE site (hand)
  - mobile_manipulator: one arm -> EE site (hand)
  - H1 humanoid:     biped     -> midpoint of both hands (torso-front)
  - Go1 quadruped:   4 legs    -> head site (mouth)
  - wheeled:         no arm    -> "pushes" ball (ball in front of base)
"""
from __future__ import annotations

import numpy as np
import mujoco


# Per-body ball + bucket world positions
BALL_TABLE = np.array([0.50, 0.00, 0.045])     # ball resting on floor in front of robot
BALL_INTO_BUCKET = np.array([0.40, -0.55, 0.10])  # ball after drop, at bottom of bucket
BUCKET_POS = np.array([0.40, -0.55, 0.0])      # bucket base position


# ===== Franka =====
# Played from a precomputed IK trajectory (data/franka_pnp_qpos.npy).
_FRANKA_QPOS_TRAJ = None
_FRANKA_BALL_TRAJ = None
_FRANKA_STEPS_PER_SEC = 25.0


def _load_franka_traj():
    global _FRANKA_QPOS_TRAJ, _FRANKA_BALL_TRAJ
    if _FRANKA_QPOS_TRAJ is None:
        from pathlib import Path
        d = Path(__file__).parent / "data"
        _FRANKA_QPOS_TRAJ = np.load(d / "franka_pnp_qpos.npy")
        _FRANKA_BALL_TRAJ = np.load(d / "franka_pnp_ball.npy")


def step_franka(model, data, t: float) -> None:
    """One-arm robot: arm reaches to ball, picks, transports, drops."""
    _load_franka_traj()
    T = _FRANKA_QPOS_TRAJ.shape[0]
    idx = int(t * _FRANKA_STEPS_PER_SEC) % T
    data.qpos[:7] = _FRANKA_QPOS_TRAJ[idx]
    data.qvel[:] = 0.0
    if model.nmocap > 0:
        data.mocap_pos[0] = _FRANKA_BALL_TRAJ[idx]
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


# ===== H1 Humanoid (biped, 2-hand grasp) =====
# qpos layout: [0:7] freejoint, [7] left_hip_yaw, [8] left_hip_roll, [9] left_hip_pitch,
# [10] left_knee, [11] left_ankle, [12] right_hip_yaw, [13] right_hip_roll, [14] right_hip_pitch,
# [15] right_knee, [16] right_ankle, [17] torso, [18] left_shoulder_pitch, [19] left_shoulder_roll,
# [20] left_shoulder_yaw, [21] left_elbow, [22] right_shoulder_pitch, [23] right_shoulder_roll,
# [24] right_shoulder_yaw, [25] right_elbow
_H1_STAND = np.array([0, 0, 0.98, 1, 0, 0, 0,
                      0, 0, -0.4, 0.8, -0.4,
                      0, 0, -0.4, 0.8, -0.4,
                      0,
                      0, 0, 0, 0,
                      0, 0, 0, 0], dtype=np.float64)


def step_humanoid(model, data, t: float) -> None:
    """Biped: stand -> squat DOWN to ball -> grasp (both hands) -> stand -> walk -> squat at bucket -> drop.

    Layout:
      - H1 starts at (0, 0, 0.98) facing +x (default).
      - Rotates to face -y (toward bucket at y=-0.55) at the start so walking is forward.
      - Squat drops pelvis from 0.98 -> 0.40, knees bend so feet stay on floor.
      - Ball stays on the floor until squat is fully down (p >= 0.50), then snaps to hand.
      - Walking phase: pelvis shifts y 0 -> -0.55 with leg cycle (alternating knees).
    """
    cycle = 10.0
    p = (t % cycle) / cycle

    q = _H1_STAND.copy()

    # ---- pelvis z (squat depth) ----
    # Standing: 0.98. Squat: 0.40. Walking: 0.98. Squat at bucket: 0.40.
    pelvis_z = 0.98
    y_walk = 0.0
    arm_reach = 0.0   # 0 = arms at sides, 1 = arms forward
    grasping = False  # ball snaps to hand only when this is True

    if p < 0.18:
        # idle: stand
        pass
    elif p < 0.45:
        # SQUAT DOWN: pelvis drops, knees bend, arms reach forward
        u = (p - 0.18) / 0.27
        pelvis_z = 0.98 - 0.58 * u   # 0.98 -> 0.40
        arm_reach = u
    elif p < 0.55:
        # at the ball: hold squat, hands at ball, GRASP NOW
        pelvis_z = 0.40
        arm_reach = 1.0
        grasping = True
    elif p < 0.70:
        # STAND UP while holding ball
        u = (p - 0.55) / 0.15
        pelvis_z = 0.40 + 0.58 * u  # 0.40 -> 0.98
        arm_reach = 1.0
        grasping = True
    elif p < 0.88:
        # WALK to bucket: shift y 0 -> -0.55, alternate leg cycle
        u = (p - 0.70) / 0.18
        y_walk = -0.55 * u
        pelvis_z = 0.98
        arm_reach = 1.0
        grasping = True
    elif p < 0.95:
        # SQUAT at bucket
        u = (p - 0.88) / 0.07
        pelvis_z = 0.98 - 0.58 * u
        arm_reach = 1.0
        grasping = True
    else:
        # release and stand
        u = (p - 0.95) / 0.05
        pelvis_z = 0.40 + 0.58 * u
        arm_reach = 1.0
        grasping = u < 0.4

    # ---- apply joint angles ----
    # Pelvis position. H1 starts at x=0 facing +x; bucket is at (0.4, -0.55, 0).
    # H1 must face -y to walk toward bucket. Default forward is +x.
    # Rotate pelvis 90 degrees clockwise (around z) so forward becomes -y.
    # Quaternion: w=cos(θ/2), z=sin(θ/2), θ=-π/2.
    pelvis_qw = np.cos(-np.pi / 4)   # √2/2
    pelvis_qz = np.sin(-np.pi / 4)   # -√2/2
    q[0] = 0.0
    q[1] = y_walk
    q[2] = pelvis_z
    q[3] = pelvis_qw
    q[4] = 0.0
    q[5] = 0.0
    q[6] = pelvis_qz

    # Leg angles for a stable squat where feet stay on the floor.
    # H1 thigh = 0.4m, calf = 0.4m. With hip_pitch=0 (thigh vertical) and
    # knee=π/2 (calf horizontal then vertical), pelvis height = 0.4m.
    # We bend knee more (1.7 rad) to keep feet flat on floor.
    squat = max(0.0, min(1.0, (0.98 - pelvis_z) / 0.58))
    q[9]  = -0.4 + squat * 0.4    # left_hip_pitch (legs more vertical when squatting)
    q[10] = 0.8 + squat * 1.0     # left_knee (bend)
    q[11] = -0.4 - squat * 0.5    # left_ankle
    q[14] = -0.4 + squat * 0.4    # right_hip_pitch
    q[15] = 0.8 + squat * 1.0     # right_knee
    q[16] = -0.4 - squat * 0.5    # right_ankle

    # Walking gait: during the walk phase, oscillate knees with a phase
    # offset between left and right. The H1 slides in y but legs cycle
    # visually to look like striding.
    if 0.70 <= p < 0.88:
        stride_phase = 2 * np.pi * 3.0 * (p - 0.70) / 0.18
        bob = 0.025 * np.sin(stride_phase * 2)  # pelvis bobs up-down twice per cycle
        q[2] += bob
        # Knee cycle: one leg lifts while the other plants
        left_lift = 0.20 * max(0, np.sin(stride_phase))
        right_lift = 0.20 * max(0, np.sin(stride_phase + np.pi))
        q[10] += left_lift
        q[15] += right_lift
        # Hip pitch oscillation for stride
        q[9]  -= 0.15 * np.sin(stride_phase)
        q[14] -= 0.15 * np.sin(stride_phase + np.pi)

    # Arms: reach forward when grasping/reaching. Both hands at same height.
    # After the quat rotation, the H1's "forward" is -y. To reach forward,
    # the shoulder_pitch axis (originally +y) needs to map to -y.
    # In the rotated frame, arm forward = shoulder_pitch = +1.4 (was -1.4).
    q[18] = 1.4 * arm_reach  # left_shoulder_pitch (forward in rotated frame)
    q[19] = 0.0              # left_shoulder_roll
    q[20] = 0.0              # left_shoulder_yaw
    q[21] = 0.9 * arm_reach  # left_elbow
    q[22] = 1.4 * arm_reach  # right_shoulder_pitch
    q[23] = 0.0              # right_shoulder_roll
    q[24] = 0.0              # right_shoulder_yaw
    q[25] = 0.9 * arm_reach  # right_elbow

    data.qpos[:] = q
    data.qvel[:] = 0.0

    # ---- ball position ----
    # Ball in front of H1 = H1 pelvis + forward * 0.30 + hand height offset
    # After quat rotation, H1's "forward" is -y, so ball is at (0, y - 0.30, ...).
    ball_floor_z = 0.045
    if grasping:
        # Ball at chest height (in front of pelvis, in the H1's local forward)
        hand_z = pelvis_z + 0.55
        b = np.array([0.0, y_walk - 0.30, hand_z])
    else:
        # Ball sits on the floor in front of the H1 (its local forward = -y)
        b = np.array([0.0, y_walk - 0.30, ball_floor_z])

    # Final release (last 5% of cycle, only after stand back up)
    if p > 0.95 and not grasping:
        b = BALL_INTO_BUCKET.copy()

    if model.nmocap > 0:
        data.mocap_pos[0] = b
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


# ===== Go1 Quadruped (mouth grasp) =====
# qpos layout: [0:7] freejoint, [7] FR_hip, [8] FR_thigh, [9] FR_calf,
# [10] FL_hip, [11] FL_thigh, [12] FL_calf, [13] RR_hip, [14] RR_thigh, [15] RR_calf,
# [16] RL_hip, [17] RL_thigh, [18] RL_calf
_GO1_STAND = np.array([0, 0, 0.27, 1, 0, 0, 0,
                       0, 0.9, -1.8,
                       0, 0.9, -1.8,
                       0, 0.9, -1.8,
                       0, 0.9, -1.8], dtype=np.float64)


def step_quadruped(model, data, t: float) -> None:
    """Quadruped: trot walk + head lowers (mouth) to ball + drop."""
    cycle = 9.0
    p = (t % cycle) / cycle
    q = _GO1_STAND.copy()

    # y position (walk toward bucket at y=-0.55)
    y_walk = 0.0
    # trot phase
    trot_phase = 0.0
    # head pitch (lower mouth to ball) — approximated by tilting trunk forward
    head_pitch = 0.0

    if p < 0.15:
        # idle
        pass
    elif p < 0.30:
        # approach: walk toward ball
        trot_phase = (p - 0.15) / 0.15
        y_walk = -0.10 * trot_phase  # walk a bit forward (to ball area)
    elif p < 0.42:
        # lower head (mouth) to ball
        u = (p - 0.30) / 0.12
        head_pitch = u * 0.3  # pitch trunk forward 0.3 rad
    elif p < 0.50:
        # at ball, head down
        head_pitch = 0.3
    elif p < 0.55:
        # lift head
        u = (p - 0.50) / 0.05
        head_pitch = 0.3 * (1 - u)
    elif p < 0.78:
        # walk to bucket
        u = (p - 0.55) / 0.23
        trot_phase = u
        y_walk = -0.10 - 0.45 * u  # walk from ball to bucket
    elif p < 0.88:
        # lower head into bucket
        u = (p - 0.78) / 0.10
        head_pitch = u * 0.3
    else:
        # lift head, ball dropped
        u = (p - 0.88) / 0.12
        head_pitch = 0.3 * (1 - u)

    # Apply trot gait (4 legs in diagonal pairs)
    if trot_phase > 0 or p < 0.30:
        # Use a fast sine for trot
        leg_phase = 2 * np.pi * 3.0 * (t % 1.0)
        amp_thigh = 0.15
        amp_calf = 0.20
        # FL + RR pair (lifted when phase < 0.5)
        lift_a = max(0, np.sin(leg_phase))
        lift_b = max(0, np.sin(leg_phase + np.pi))
        q[8] = 0.9 + amp_thigh * lift_a    # FR_thigh
        q[9] = -1.8 - amp_calf * lift_a    # FR_calf
        q[11] = 0.9 + amp_thigh * lift_b   # FL_thigh
        q[12] = -1.8 - amp_calf * lift_b   # FL_calf
        q[14] = 0.9 + amp_thigh * lift_a   # RR_thigh
        q[15] = -1.8 - amp_calf * lift_a   # RR_calf
        q[17] = 0.9 + amp_thigh * lift_b   # RL_thigh
        q[18] = -1.8 - amp_calf * lift_b   # RL_calf

    # Apply trunk translation (y_walk)
    q[1] = y_walk
    # Apply head pitch (trunk tilt forward — use the freejoint quat rotation around X)
    # freejoint qpos: [x, y, z, qw, qx, qy, qz]
    if head_pitch != 0.0:
        # Half-angle quaternion for rotation around X axis
        half = head_pitch * 0.5
        q[3] = np.cos(half)  # qw
        q[4] = np.sin(half)  # qx
        q[5] = 0.0
        q[6] = 0.0

    data.qpos[:] = q
    data.qvel[:] = 0.0

    # Ball at "mouth" — head site is at (0.3, 0, 0) in trunk frame
    # When trunk is at y_walk with head_pitch tilt, the world head position is roughly:
    #   trunk + R(quat) @ (0.3, 0, 0)
    # For simplicity, use approximate position:
    mouth_pos = np.array([0.30, y_walk + 0.0, 0.27 - head_pitch * 0.2])

    if p < 0.30:
        b = BALL_TABLE
    elif p < 0.42:
        u = (p - 0.30) / 0.12
        b = BALL_TABLE * (1 - u) + mouth_pos * u
    elif p < 0.55:
        b = mouth_pos
    elif p < 0.78:
        b = mouth_pos
    elif p < 0.85:
        u = (p - 0.78) / 0.07
        b = mouth_pos * (1 - u) + BALL_INTO_BUCKET * u
    else:
        b = BALL_INTO_BUCKET

    if model.nmocap > 0:
        data.mocap_pos[0] = b
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


# ===== Mobile Manipulator (1 arm, hand grasp) =====
# Use fallback env's joint layout: 5 joints (base_x, base_y, shoulder, elbow, wrist)
# qpos layout: 5 joints directly
_MM_STAND = np.array([0.0, 0.0, 0.0, 0.5, 0.0])  # arm angled up


def step_mobile_manipulator(model, data, t: float) -> None:
    """Mobile base + 1 arm: roll to ball, arm reaches, grasp, roll to bucket, drop."""
    cycle = 9.0
    p = (t % cycle) / cycle

    # base_x and base_y are hinge joints at the base body
    # In fallback XML, base is at (0,0,0.15), arm at (0,0,0.1) of base, EE at end of forearm
    # The "shoulder" rotates the arm, "elbow" the forearm, "wrist" the end
    # base_x rotates around Y axis (x motion), base_y around X axis (y motion)
    # But these are hinge joints without prismatic... so this is a hack for visual only.

    q = _MM_STAND.copy()
    base_x = 0.0
    base_y = 0.0
    shoulder = 0.5
    elbow = -1.0
    wrist = 0.0

    if p < 0.15:
        # idle
        pass
    elif p < 0.30:
        # roll toward ball area (x=0.5)
        u = (p - 0.15) / 0.15
        base_x = 0.5 * u
    elif p < 0.45:
        # reach arm down to ball
        u = (p - 0.30) / 0.15
        shoulder = 0.5 - u * 1.2  # angle down
        elbow = -1.0 + u * 1.5    # bend
        wrist = u * 0.5
    elif p < 0.55:
        # at ball
        shoulder = -0.7
        elbow = 0.5
        wrist = 0.5
    elif p < 0.65:
        # lift arm
        u = (p - 0.55) / 0.10
        shoulder = -0.7 + u * 1.0
        elbow = 0.5 - u * 1.0
        wrist = 0.5 - u * 0.5
    elif p < 0.78:
        # roll to bucket (x back to 0.4, y to -0.55)
        u = (p - 0.65) / 0.13
        base_x = 0.5 - 0.1 * u
        base_y = -0.55 * u
        shoulder = -0.2  # arm up
    elif p < 0.88:
        # reach down into bucket
        u = (p - 0.78) / 0.10
        shoulder = -0.2 - u * 0.7
        elbow = u * 0.8
    else:
        # lift, return to start
        u = (p - 0.88) / 0.12
        shoulder = -0.9 + u * 0.7
        elbow = 0.8 - u * 0.8
        if u > 0.5:
            base_x = 0.4 * (1 - u)
            base_y = -0.55 * (1 - u)

    q[0] = base_x
    q[1] = base_y
    q[2] = shoulder
    q[3] = elbow
    q[4] = wrist
    data.qpos[:] = q
    data.qvel[:] = 0.0

    # Ball at EE (approximate)
    # In the fallback env, EE site is at (0.25, 0, 0) of the forearm
    # World EE position depends on base + arm pose. For simplicity, hardcode the path.
    if p < 0.30:
        b = BALL_TABLE
    elif p < 0.45:
        u = (p - 0.30) / 0.15
        b = BALL_TABLE * (1 - u) + np.array([0.5, 0.0, 0.20]) * u
    elif p < 0.65:
        b = np.array([0.5, 0.0, 0.20 + (0.20 if p < 0.55 else 0.20 - (p - 0.55) * 2)])
    elif p < 0.78:
        b = np.array([0.5 - (p - 0.65) * 0.4, -0.55 * (p - 0.65) / 0.13, 0.35])
    elif p < 0.85:
        u = (p - 0.78) / 0.07
        b = np.array([0.4, -0.55, 0.35 - u * 0.25])
    else:
        b = BALL_INTO_BUCKET

    if model.nmocap > 0:
        data.mocap_pos[0] = b
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


# ===== Wheeled (no arm, push ball) =====
_WHEEL_STAND = np.array([0.0, 0.0])


def step_wheeled(model, data, t: float) -> None:
    """Wheeled: roll forward, push ball to bucket area, return."""
    cycle = 7.0
    p = (t % cycle) / cycle

    # base has 2 hinge joints (x around y, y around x) — visual only
    if p < 0.20:
        # idle
        base_x, base_y = 0.0, 0.0
    elif p < 0.50:
        # roll forward toward bucket
        u = (p - 0.20) / 0.30
        base_x = 0.0
        base_y = -0.55 * u
    elif p < 0.65:
        # hold at bucket
        u = (p - 0.50) / 0.15
        base_x = 0.0
        base_y = -0.55
    else:
        # roll back
        u = (p - 0.65) / 0.35
        base_x = 0.0
        base_y = -0.55 * (1 - u)

    data.qpos[:2] = [base_x, base_y]
    data.qvel[:] = 0.0

    # Ball is "pushed" in front of the base
    ball_in_front = np.array([0.20, base_y - 0.15, 0.045])
    if p < 0.20:
        b = BALL_TABLE
    elif p < 0.50:
        u = (p - 0.20) / 0.30
        b = BALL_TABLE * (1 - u) + ball_in_front * u
    elif p < 0.60:
        # ball at bucket
        u = (p - 0.50) / 0.10
        b = ball_in_front * (1 - u) + BALL_INTO_BUCKET * u
    else:
        b = BALL_INTO_BUCKET

    if model.nmocap > 0:
        data.mocap_pos[0] = b
        data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


# Dispatch table
MOTION_FNS = {
    "franka": step_franka,
    "humanoid": step_humanoid,
    "quadruped": step_quadruped,
    "mobile_manipulator": step_mobile_manipulator,
    "wheeled": step_wheeled,
}


__all__ = ["MOTION_FNS", "BALL_TABLE", "BALL_INTO_BUCKET", "BUCKET_POS"]
