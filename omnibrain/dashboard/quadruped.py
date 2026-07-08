"""Quadruped dashboard: Unitree Go2 follows a zigzag dotted line.

This is a separate module from app.py (Franka dashboard) — each dashboard has
its own:
  - State dataclass (QState)
  - MuJoCo model / data / renderer
  - Command queue / worker thread
  - HTTP routes (mounted under /quadruped/ in app.py)

Walking is procedural (not learned): the base is moved kinematically along the
known zigzag waypoints, and the leg joints animate with a periodic gait. This
is honest — there's no ML model pretending to "learn" the path; the path is
hard-coded in the scene, and we drive the robot along it.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np


# ----- Scene config -----
GO2_XML = Path.home() / "mujoco_menagerie" / "unitree_go2" / "go2.xml"

# Track layout (left to right):
#   [GREEN START DRUM]  gap  [ROBOT START]  zigzag  [ROBOT END]  gap  [RED FINISH DRUM]
# Compact layout (~4.8 m total) so the whole track fits in frame at a
# reasonable zoom and the Go2 doesn't look like a grasshopper.
START_DRUM = (-0.4, 0.0)   # green drum, leftmost
FINISH_DRUM = (4.4, 0.0)   # red drum, rightmost

# Zigzag path the robot walks (its start at the left end, end at the right end).
ZIGZAG_WAYPOINTS = [
    (0.0, 0.0),   # robot start
    (0.8, 0.4),
    (1.6, -0.4),
    (2.4, 0.4),
    (3.2, -0.4),
    (4.0, 0.0),   # robot end
]
START_XY = ZIGZAG_WAYPOINTS[0]
FINISH_XY = ZIGZAG_WAYPOINTS[-1]

# Stop waypoints are the same — robot stops at the natural end of the zigzag.
FINISH_STOP_WAYPOINTS = ZIGZAG_WAYPOINTS
START_STOP_WAYPOINTS = list(reversed(ZIGZAG_WAYPOINTS))

# Standing base height (from Go2 home keyframe z).
STAND_Z = 0.27
# Belly-down height (knees and thighs tucked, belly close to ground).
BELLY_Z = 0.10

# Walking speed (m/s base motion). At step_dt=0.05s -> 0.02 m per step.
WALK_SPEED = 0.4
STEP_DT = 0.05  # seconds per control step

# Standing leg ctrl = [hip=0, thigh=0.9, calf=-1.8] for each leg.
STAND_LEG_CTRL = [0.0, 0.9, -1.8] * 4  # FL FR RL RR


@dataclass
class QState:
    """Per-dashboard state for the quadruped. No shared globals with Franka."""

    model: Optional[mujoco.MjModel] = None
    data: Optional[mujoco.MjData] = None
    renderer: Optional["mujoco.Renderer"] = None

    state: str = "idle"  # idle | walking | belly_down | standing_up | turning | walking_back | resetting
    base_pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, STAND_Z]))
    base_yaw: float = 0.0  # rotation around z, radians
    facing_forward: bool = True  # True = facing finish (initial), False = facing start
    on_belly: bool = False
    log: list = field(default_factory=list)
    last_action: str = ""
    last_result: str = ""
    step_count: int = 0

    lock: threading.Lock = field(default_factory=threading.Lock)
    cmd_queue: queue.Queue = field(default_factory=queue.Queue)


# ----- Scene builder -----
def _build_track_geom(spec: mujoco.MjSpec) -> None:
    """Add the floor + dotted line + START/FINISH markers to the worldbody."""
    # Floor: half-extent 30m (so 60x60 m world). Much bigger than the
    # track so the gray plane always extends well past the markers and the
    # robot, no matter where the camera is.
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[30.0, 30.0, 0.1],
        pos=[0, 0, 0],
        rgba=[0.85, 0.85, 0.85, 1.0],
    )

    # Dotted line: small white spheres along each segment between waypoints.
    DOT_RADIUS = 0.04
    DOT_SPACING = 0.15  # along each segment
    for i in range(len(ZIGZAG_WAYPOINTS) - 1):
        ax, ay = ZIGZAG_WAYPOINTS[i]
        bx, by = ZIGZAG_WAYPOINTS[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        n_dots = max(2, int(seg_len / DOT_SPACING))
        for k in range(n_dots):
            t = k / max(1, n_dots - 1)
            x = ax + t * (bx - ax)
            y = ay + t * (by - ay)
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[DOT_RADIUS],
                pos=[x, y, 0.005],
                rgba=[1.0, 1.0, 1.0, 1.0],
            )

    # START marker: green drum at first waypoint. Smaller radius (0.12 m) so
    # the robot (which sits 0.5m before it) doesn't overlap visually.
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.12, 0.12, 0.005],
        pos=[START_DRUM[0], START_DRUM[1], 0.005],
        rgba=[0.2, 0.9, 0.3, 1.0],
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.06],
        pos=[START_DRUM[0], START_DRUM[1], 0.18],
        rgba=[0.2, 0.9, 0.3, 1.0],
    )

    # FINISH marker: red drum at last waypoint before robot's end. Same size.
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.12, 0.12, 0.005],
        pos=[FINISH_DRUM[0], FINISH_DRUM[1], 0.005],
        rgba=[0.95, 0.2, 0.2, 1.0],
    )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.06],
        pos=[FINISH_DRUM[0], FINISH_DRUM[1], 0.18],
        rgba=[0.95, 0.2, 0.2, 1.0],
    )


def build_scene(start_xy=START_XY, yaw=0.0) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the Go2 model + track. Returns (model, data)."""
    if not GO2_XML.exists():
        raise FileNotFoundError(f"Go2 scene XML not found at {GO2_XML}")
    spec = mujoco.MjSpec.from_file(str(GO2_XML))
    # Increase offscreen framebuffer so the renderer can do 1280x720 without
    # exceeding the default 640x480 cap. Without this, Renderer(1280,720) raises.
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    _build_track_geom(spec)
    model = spec.compile()
    data = mujoco.MjData(model)

    # Set initial qpos: freejoint base + 12 leg joints
    # qpos layout: [x, y, z, qw, qx, qy, qz, leg0_hip, leg0_thigh, leg0_calf, ...]
    # Standing ctrl (motors): [0, 0.9, -1.8] per leg
    data.qpos[0] = start_xy[0]
    data.qpos[1] = start_xy[1]
    data.qpos[2] = STAND_Z
    # Quaternion for yaw rotation around z (w, x, y, z)
    data.qpos[3] = math.cos(yaw / 2.0)
    data.qpos[4] = 0.0
    data.qpos[5] = 0.0
    data.qpos[6] = math.sin(yaw / 2.0)
    # Leg joints at standing pose (matches Go2 home keyframe)
    for i in range(12):
        data.qpos[7 + i] = STAND_LEG_CTRL[i]
    data.ctrl[:] = STAND_LEG_CTRL
    mujoco.mj_forward(model, data)
    return model, data


def _yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    """Return (w, x, y, z) for a pure yaw rotation around z."""
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def _quat_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    """Extract yaw from a quaternion."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


# ----- Action handlers -----
def _set_base(state: QState, x: float, y: float, z: float, yaw: float) -> None:
    """Kinematically set the Go2 base position + orientation. Legs stay under PD."""
    state.base_pos = np.array([x, y, z])
    state.base_yaw = yaw
    state.data.qpos[0] = x
    state.data.qpos[1] = y
    state.data.qpos[2] = z
    qw, qx, qy, qz = _yaw_to_quat(yaw)
    state.data.qpos[3] = qw
    state.data.qpos[4] = qx
    state.data.qpos[5] = qy
    state.data.qpos[6] = qz


def _set_legs_standing(state: QState) -> None:
    state.data.ctrl[:] = STAND_LEG_CTRL
    # Also set qpos so the kinematic position is correct regardless of dynamics.
    for i in range(12):
        state.data.qpos[7 + i] = STAND_LEG_CTRL[i]


def _set_legs_belly(state: QState) -> None:
    """Folded legs: hip out, thigh back, calf tucked. Approximation of belly-down pose."""
    belly_qpos = [0.6, 1.4, -2.5] * 4  # FL FR RL RR
    state.data.ctrl[:] = belly_qpos
    for i in range(12):
        state.data.qpos[7 + i] = belly_qpos[i]


def _gait_qpos(t_step: int, speed_sign: float = 1.0) -> list[float]:
    """Per-leg joint angles for a trot gait (kinematic, written to qpos).

    Trot pattern: FL+RR lift together (one half-cycle), FR+RL lift together
    (other half-cycle). Each step's phase determines which diagonal pair is
    "in swing" vs "in stance". Standing pose is [hip=0, thigh=0.9, calf=-1.8].

    Args:
        t_step: monotonically increasing step index.
        speed_sign: +1 = forward, -1 = backward (flips hip-swing direction).

    Returns:
        12-vector [FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf,
                   RL_hip, RL_thigh, RL_calf, RR_hip, RR_thigh, RR_calf]
    """
    # 12-step period. Each step advances phase by ~30° (= pi/6).
    phase = (t_step % 12) * (2.0 * math.pi / 12.0)
    # Sinusoidal swing for hip abduction (lateral leg lift/swing).
    swing = 0.30 * math.sin(phase)
    # Vertical lift: only positive half (leg raises off ground) — negative half
    # would push the leg through the floor, so clip to zero.
    lift = 0.45 * max(0.0, math.sin(phase))
    # Knee flexion during swing (calf bends back as leg lifts).
    knee = -0.30 * max(0.0, math.sin(phase))
    # Standing pose targets
    HIP_REST, THIGH_REST, CALF_REST = 0.0, 0.9, -1.8
    # Diagonal pairs: FL+RR vs FR+RL. Use phase + pi for one diagonal so they
    # alternate.
    fl = [HIP_REST + swing, THIGH_REST - lift * 0.5, CALF_REST + knee]
    fr = [HIP_REST - swing, THIGH_REST - lift * 0.5, CALF_REST + knee]
    rl = [HIP_REST - swing, THIGH_REST - lift * 0.5, CALF_REST + knee]
    rr = [HIP_REST + swing, THIGH_REST - lift * 0.5, CALF_REST + knee]
    # Alternate which diagonal is in swing: every other step, FL+RR is up then FR+RL.
    if (t_step // 6) % 2 == 0:
        fl[0] = HIP_REST + swing
        rr[0] = HIP_REST + swing
        fr[0] = HIP_REST - swing
        rl[0] = HIP_REST - swing
    else:
        fl[0] = HIP_REST - swing
        rr[0] = HIP_REST - swing
        fr[0] = HIP_REST + swing
        rl[0] = HIP_REST + swing
    if speed_sign < 0:
        # Reverse leg swing direction (still alternating diagonals).
        fl[0] = -fl[0] + 2 * HIP_REST
        fr[0] = -fr[0] + 2 * HIP_REST
        rl[0] = -rl[0] + 2 * HIP_REST
        rr[0] = -rr[0] + 2 * HIP_REST
    return fl + fr + rl + rr


def _walk_along_path(state: QState, waypoints: list[tuple[float, float]], facing_forward: bool) -> str:
    """Walk the base along the given waypoints in order. Return 'ok' or 'fail'."""
    base_xy = np.array([state.base_pos[0], state.base_pos[1]])
    step_per_call = WALK_SPEED * STEP_DT
    max_steps = 2000  # safety cap

    # Convert waypoints to numpy segments
    segments = []
    for i in range(len(waypoints) - 1):
        a = np.array(waypoints[i], dtype=float)
        b = np.array(waypoints[i + 1], dtype=float)
        segments.append((a, b))

    state.log.append(f"walk: waypoints={len(waypoints)}, base_xy={base_xy.round(2).tolist()}, segments={len(segments)}, facing_forward={facing_forward}")

    if not segments:
        return "fail: not enough waypoints"

    # Find which segment we're on (closest projection). If we're EXACTLY at a
    # waypoint, prefer the FIRST segment (so we move forward, not break).
    seg_idx = 0
    seg_t = 0.0
    best_dist = float("inf")
    for i, (a, b) in enumerate(segments):
        ab = b - a
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-9:
            continue
        t = float(np.dot(base_xy - a, ab) / ab_len2)
        t_clamped = max(0.0, min(1.0, t))
        proj = a + t_clamped * ab
        d = float(np.linalg.norm(base_xy - proj))
        # Strict less-than (no tie-breaker — keep FIRST matching segment).
        if d < best_dist:
            best_dist = d
            seg_idx = i
            seg_t = t_clamped
        state.log.append(f"walk: scan i={i} d={d:.3f} t_clamp={t_clamped:.3f} -> seg_idx={seg_idx}")
    state.log.append(f"walk: start at {base_xy.round(2).tolist()}, seg_idx={seg_idx}, seg_t={seg_t:.3f}")

    for step_i in range(max_steps):
        # Advance along current segment by step_per_call
        a, b = segments[seg_idx]
        ab = b - a
        ab_len = float(np.linalg.norm(ab))
        if ab_len < 1e-9:
            seg_idx += 1
            if seg_idx >= len(segments):
                break
            continue

        new_t = seg_t + step_per_call / ab_len
        if new_t >= 1.0:
            seg_t = 1.0
        else:
            seg_t = new_t
        base_xy = a + seg_t * ab
        # Direction of travel — robot always faces the way it's walking
        # (no walking sideways or backward).
        dir_vec = ab / ab_len
        yaw = math.atan2(dir_vec[1], dir_vec[0])

        _set_base(state, base_xy[0], base_xy[1], STAND_Z, yaw)
        # Animate legs kinematically — write joint angles directly to qpos and
        # use mj_forward (no dynamics). Legs visibly cycle without sliding.
        gait = _gait_qpos(state.step_count, +1 if facing_forward else -1)
        for i in range(12):
            state.data.qpos[7 + i] = gait[i]
        state.data.ctrl[:] = gait
        mujoco.mj_forward(state.model, state.data)
        state.step_count += 1
        if step_i % 50 == 0:
            state.log.append(f"walk: step {step_i} seg={seg_idx} t={seg_t:.3f} xy={base_xy.round(2).tolist()}")
        time.sleep(STEP_DT)

        # Check if we reached the end of the last segment
        if seg_t >= 1.0 and seg_idx == len(segments) - 1:
            state.log.append(f"walk: done after {step_i+1} steps at {base_xy.round(2).tolist()}")
            break
        if seg_t >= 1.0:
            seg_idx += 1
            seg_t = 0.0
            if seg_idx >= len(segments):
                break

    return "ok"


def _animate_belly(state: QState, target_z: float, n_steps: int = 30) -> None:
    """Smoothly lower/raise base z from current to target_z over n_steps."""
    start_z = float(state.data.qpos[2])
    if target_z < start_z:
        # Going down: also fold the legs gradually
        for s in range(n_steps):
            t = (s + 1) / n_steps
            z = start_z + (target_z - start_z) * t
            # Interpolate leg qpos from standing to belly pose
            belly_qpos = np.array([0.6, 1.4, -2.5] * 4)
            stand = np.array(STAND_LEG_CTRL)
            leg_qpos = stand + (belly_qpos - stand) * t
            state.data.ctrl[:] = leg_qpos
            for i in range(12):
                state.data.qpos[7 + i] = leg_qpos[i]
            _set_base(state, state.data.qpos[0], state.data.qpos[1], z, state.base_yaw)
            mujoco.mj_forward(state.model, state.data)
            state.step_count += 1
            time.sleep(STEP_DT)
    else:
        # Going up: unfold legs first, then raise base
        for s in range(n_steps // 2):
            t = (s + 1) / (n_steps // 2)
            belly_qpos = np.array([0.6, 1.4, -2.5] * 4)
            stand = np.array(STAND_LEG_CTRL)
            leg_qpos = belly_qpos + (stand - belly_qpos) * t
            state.data.ctrl[:] = leg_qpos
            for i in range(12):
                state.data.qpos[7 + i] = leg_qpos[i]
            mujoco.mj_forward(state.model, state.data)
            state.step_count += 1
            time.sleep(STEP_DT)
        for s in range(n_steps // 2):
            t = (s + 1) / (n_steps // 2)
            z = start_z + (target_z - start_z) * t
            _set_base(state, state.data.qpos[0], state.data.qpos[1], z, state.base_yaw)
            state.data.ctrl[:] = STAND_LEG_CTRL
            for i in range(12):
                state.data.qpos[7 + i] = STAND_LEG_CTRL[i]
            mujoco.mj_forward(state.model, state.data)
            state.step_count += 1
            time.sleep(STEP_DT)


def _animate_turn(state: QState, delta_yaw: float, n_steps: int = 30) -> None:
    """Smoothly rotate base by delta_yaw (radians). Engages a slow gait so
    the legs cycle visibly during the turn (not just sliding on standing pose)."""
    start_yaw = state.base_yaw
    for s in range(n_steps):
        t = (s + 1) / n_steps
        yaw = start_yaw + delta_yaw * t
        _set_base(state, state.data.qpos[0], state.data.qpos[1], state.data.qpos[2], yaw)
        # Slow in-place gait so legs visibly cycle during the turn.
        gait = _gait_qpos(state.step_count, +1)
        for i in range(12):
            state.data.qpos[7 + i] = gait[i]
        state.data.ctrl[:] = gait
        mujoco.mj_forward(state.model, state.data)
        state.step_count += 1
        time.sleep(STEP_DT)


# ----- Public action API -----
def q_action_start(state: QState) -> dict:
    """Walk from current position toward FINISH (stopping 30cm before the marker),
    then lay down on belly."""
    with state.lock:
        if state.state != "idle":
            return {"ok": False, "error": f"cannot start from state={state.state}"}
        state.state = "walking"
        state.last_action = "start"
    state.log.append(f"start: walking from {tuple(state.base_pos[:2].round(2))} toward finish {FINISH_XY}")
    _walk_along_path(state, FINISH_STOP_WAYPOINTS, facing_forward=True)
    state.log.append(f"start: reached finish area, lying down")
    _animate_belly(state, BELLY_Z, n_steps=30)
    with state.lock:
        state.state = "belly_down"
        state.on_belly = True
        state.last_result = "start: at finish area, belly down"
        state.log.append(state.last_result)
    return {"ok": True, "result": state.last_result}


def q_action_turn_around(state: QState) -> dict:
    """Stand up from belly, turn around, walk back to START (stop 30cm before marker)."""
    with state.lock:
        if state.state != "belly_down":
            return {"ok": False, "error": f"cannot turn_around from state={state.state}"}
        state.state = "standing_up"
        state.last_action = "turn_around"
    state.log.append("turn_around: standing up")
    _animate_belly(state, STAND_Z, n_steps=30)
    with state.lock:
        state.state = "turning"
    state.log.append("turn_around: rotating 180°")
    _animate_turn(state, math.pi, n_steps=30)
    state.facing_forward = False
    # Walk back along the reversed path (START_STOP_WAYPOINTS already is the
    # reverse of ZIGZAG_WAYPOINTS). Stop 30cm before the START marker.
    with state.lock:
        state.state = "walking_back"
    state.log.append(f"turn_around: walking back to start")
    _walk_along_path(state, START_STOP_WAYPOINTS, facing_forward=False)
    with state.lock:
        state.state = "idle"
        state.on_belly = False
        state.facing_forward = True  # robot now back at start, facing finish again
        state.log.append("turn_around: turning to face finish")
    # Animate the final 180° turn so it doesn't snap from facing -x to +x.
    # current yaw is roughly +π (faced -x while walking back); rotate to 0.
    _animate_turn(state, -state.base_yaw, n_steps=30)
    _set_legs_standing(state)
    with state.lock:
        state.last_result = "turn_around: standing at start, facing finish"
        state.log.append(state.last_result)
    return {"ok": True, "result": state.last_result}


def q_action_reset(state: QState) -> dict:
    """Snap to start position, standing, facing finish. Also clears the
    action log so it starts fresh (matches Franka dashboard behavior)."""
    with state.lock:
        state.state = "resetting"
        state.last_action = "reset"
    _set_base(state, START_XY[0], START_XY[1], STAND_Z, 0.0)
    state.facing_forward = True
    state.on_belly = False
    _set_legs_standing(state)
    for _ in range(10):
        mujoco.mj_step(state.model, state.data)
    with state.lock:
        state.state = "idle"
        state.last_result = "reset: standing at start, facing finish"
        # Match Franka: replace log with just the latest result so the panel
        # clears on reset.
        state.log = [state.last_result]
    return {"ok": True, "result": state.last_result}