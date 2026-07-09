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
    # Target XY for the next "start" action. If set (by startup perception),
    # q_action_start walks straight to it instead of the hardcoded zigzag.
    target_xy: Optional[tuple[float, float]] = None
    # Perceived drum positions, populated by startup perception and refreshed
    # after each arrival in the patrol loop. Used by pick_further_drum().
    red_drum_xy: Optional[tuple[float, float]] = None
    green_drum_xy: Optional[tuple[float, float]] = None
    # Set by the reset handler when a patrol is running. The patrol loop checks
    # this at every iteration and breaks + does the reset inline when set.
    reset_pending: bool = False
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
                # Orange dots — much better contrast against the gray floor
                # than the original white. White dots on a lit gray plane
                # essentially disappeared in render.
                rgba=[1.0, 0.5, 0.0, 1.0],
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


def _set_robot_color_dark_grey(spec: mujoco.MjSpec) -> None:
    """Override all robot materials to a single dark grey color.

    go2.xml defines 4 materials (metal, black, white, gray). The robot looks
    silver/white in render. Override every one to dark grey so the whole
    robot reads as one uniform dark color (rgba 0.2 0.2 0.2 1).
    """
    dark_grey = [0.2, 0.2, 0.2, 1.0]
    for name in ("metal", "black", "white", "gray"):
        try:
            spec.material(name).rgba = dark_grey
        except Exception:
            # If a material isn't found for some reason, skip — better than
            # crashing startup just because the Menagerie XML changed a name.
            pass


def _add_scene_lights(spec: mujoco.MjSpec) -> None:
    """Add 3 lights via MjSpec (matching the Franka scene setup).

    go2.xml ships with no lights, so the scene was dark. Three lights:
      1. Soft ambient from above — fills the whole 60x60 m plane.
      2. Spot aimed at the track midpoint, ~3 m up — lights the zigzag path.
      3. Soft fill from the camera side so the far side of the track is visible.

    Light positions are tuned for the small 4 m zigzag track centered around
    (2, 0). The 60 m floor is mostly empty space, so we don't try to light
    every corner — just where the robot and the dotted line actually live.
    """
    spec.worldbody.add_light(
        name="ambient",
        pos=[2.0, 0.0, 8.0],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.55, 0.55, 0.55],
        specular=[0.15, 0.15, 0.15],
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="track_spot",
        pos=[2.0, 0.0, 3.0],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        cutoff=60.0,
        exponent=3.0,
        attenuation=[0.5, 0.05, 0.0],
        diffuse=[0.95, 0.95, 0.95],
        specular=[0.25, 0.25, 0.25],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill",
        pos=[2.0, 1.5, 2.0],
        dir=[0, -0.4, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.30, 0.30, 0.35],
        specular=[0.10, 0.10, 0.10],
        castshadow=False,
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
    _set_robot_color_dark_grey(spec)
    _add_scene_lights(spec)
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
        # Allow reset to interrupt the walk immediately (don't wait for the
        # current walk segment to finish). The reset handler sets this flag.
        if state.reset_pending or state.state == "resetting":
            state.log.append("walk: interrupted by reset, returning")
            return "interrupted"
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
def _build_zigzag_to_target(start_xy, end_xy):
    """Transform the hardcoded ZIGZAG_WAYPOINTS to a path from start_xy to end_xy.

    The original ZIGZAG_WAYPOINTS go from (0,0) to (4,0) with y-swings of 0.4.
    We scale the relative position by the new x-distance, so any start-end
    pair produces the same swinging-zigzag shape.
    """
    s = np.array(start_xy, dtype=float)
    e = np.array(end_xy, dtype=float)
    orig_start = np.array(ZIGZAG_WAYPOINTS[0], dtype=float)
    orig_end = np.array(ZIGZAG_WAYPOINTS[-1], dtype=float)
    orig_dx = orig_end[0] - orig_start[0]
    new_dx = e[0] - s[0]
    scale = new_dx / orig_dx if abs(orig_dx) > 1e-6 else 1.0
    result = []
    for w in ZIGZAG_WAYPOINTS:
        w_arr = np.array(w, dtype=float)
        rel = (w_arr - orig_start) * scale
        new_pos = s + rel
        result.append((float(new_pos[0]), float(new_pos[1])))
    return result


def _pick_further_drum(red, green, base_xy):
    """Return whichever drum is FARTHER from base_xy. Falls back gracefully
    if only one (or neither) drum is known.
    """
    if red is None and green is None:
        return None
    if red is None:
        return green
    if green is None:
        return red
    d_red = math.hypot(red[0] - base_xy[0], red[1] - base_xy[1])
    d_green = math.hypot(green[0] - base_xy[0], green[1] - base_xy[1])
    return red if d_red > d_green else green


def q_action_start(state: QState) -> dict:
    """Autonomous patrol: walk the zigzag to whichever drum is further, lie down,
    re-detect, stand up, walk to the other drum, lie down, repeat.

    Loops until the user presses Reset (which sets state to 'resetting' or
    'idle', breaking the loop).
    """
    with state.lock:
        if state.state != "idle":
            return {"ok": False, "error": f"cannot start from state={state.state}"}
        state.state = "walking"
        state.last_action = "start"

    # Lazy import to avoid circular dependency: quadruped imports perception
    # at module load, and the dashboard imports quadruped.
    from omnibrain.dashboard.perception import redetect

    camera_cfg = {
        "azimuth": 90.0,
        "elevation": -20.0,
        "distance": 4.5,
        "lookat": [
            (START_DRUM[0] + FINISH_DRUM[0]) / 2.0,
            (START_DRUM[1] + FINISH_DRUM[1]) / 2.0,
            0.4,
        ],
    }

    cycle = 0
    while True:
        # Allow reset to break the loop.
        with state.lock:
            if state.reset_pending or state.state == "resetting" or state.state == "idle":
                state.reset_pending = False
                state.log.append("patrol: interrupted by reset, snapping to start")
                _set_base(state, START_XY[0], START_XY[1], STAND_Z, 0.0)
                state.facing_forward = True
                state.on_belly = False
                _set_legs_standing(state)
                for _ in range(10):
                    mujoco.mj_step(state.model, state.data)
                state.state = "idle"
                state.last_result = "reset: standing at start, facing finish"
                state.log = [state.last_result]
                return {"ok": True, "result": state.last_result}
            facing = state.facing_forward

        # First walk uses the hardcoded forward path (no detection). All
        # subsequent walks pick the direction from detection that fires
        # AFTER the previous lying-down.
        if cycle == 0:
            waypoints = list(ZIGZAG_WAYPOINTS)
            with state.lock:
                state.log.append("start: first walk, going forward to red drum")
        else:
            # Detection just fired (after the previous lying down) — use
            # whichever drum is further from the current base.
            with state.lock:
                red = state.red_drum_xy
                green = state.green_drum_xy
                base_xy = (float(state.base_pos[0]), float(state.base_pos[1]))
            if red is not None and green is not None:
                d_red = math.hypot(red[0] - base_xy[0], red[1] - base_xy[1])
                d_green = math.hypot(green[0] - base_xy[0], green[1] - base_xy[1])
                # If green is further, walk reversed; else forward.
                if d_green > d_red:
                    waypoints = list(reversed(ZIGZAG_WAYPOINTS))
                    direction = "reversed (to green drum)"
                else:
                    waypoints = list(ZIGZAG_WAYPOINTS)
                    direction = "forward (to red drum)"
            else:
                # Detection missing one or both — fall back to alternation.
                if cycle % 2 == 1:
                    waypoints = list(reversed(ZIGZAG_WAYPOINTS))
                    direction = "reversed (fallback)"
                else:
                    waypoints = list(ZIGZAG_WAYPOINTS)
                    direction = "forward (fallback)"
            with state.lock:
                state.log.append(
                    f"patrol: detected red={red} green={green} -> going {direction}"
                )
        # Walk the hardcoded zigzag (no scaling, no 30cm stop).
        with state.lock:
            state.state = "walking"
            state.target_xy = waypoints[-1]
        _walk_along_path(state, waypoints, facing_forward=facing)

        # Lie down at the end of the path.
        with state.lock:
            state.state = "lying_down"
        _animate_belly(state, BELLY_Z, n_steps=30)
        with state.lock:
            state.state = "belly_down"
            state.on_belly = True
            state.log.append(f"patrol: arrived at {tuple(round(v, 2) for v in waypoints[-1])}, lying down")

        # ONLY now do the next detection — the user wants recognition
        # to fire only after lying down, not at the start of each walk.
        try:
            detected = redetect(state.model, state.data, ["red_drum", "green_drum"], camera_config=camera_cfg)
            with state.lock:
                if detected.get("red_drum") is not None:
                    state.red_drum_xy = (float(detected["red_drum"][0]), float(detected["red_drum"][1]))
                if detected.get("green_drum") is not None:
                    state.green_drum_xy = (float(detected["green_drum"][0]), float(detected["green_drum"][1]))
            with state.lock:
                state.log.append(
                    f"patrol: re-detect red={state.red_drum_xy} green={state.green_drum_xy}"
                )
        except Exception as e:
            with state.lock:
                state.log.append(f"patrol: re-detect failed: {e}")

        # Stand back up.
        with state.lock:
            state.state = "standing_up"
        _animate_belly(state, STAND_Z, n_steps=30)
        with state.lock:
            state.on_belly = False
            state.facing_forward = not state.facing_forward
            state.log.append(f"patrol: stood up, now facing {'forward' if state.facing_forward else 'backward'}")

        cycle += 1


def q_action_reset(state: QState) -> dict:
    """Snap to start position, standing, facing finish. Clears the action log.

    If a patrol is running, sets reset_pending=True and lets the patrol loop
    do the actual reset at its next iteration check (avoids stepping on the
    walk's internal mj_step). If idle, does the reset inline.
    """
    patrol_states = ("walking", "lying_down", "belly_down", "standing_up")
    with state.lock:
        if state.state in patrol_states:
            state.reset_pending = True
            state.last_action = "reset"
            return {
                "ok": True,
                "result": "reset queued, will run when patrol reaches next checkpoint",
            }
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
        state.log = [state.last_result]
    return {"ok": True, "result": state.last_result}