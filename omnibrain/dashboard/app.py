"""Franka pick-and-place dashboard with REAL model inference (LowLevelController).

Architecture:
  - One Franka model preloaded at startup (Menagerie FR3 + mocap ball + bucket).
  - State machine: idle | holding | task_running
  - Endpoints:
      POST /api/command/pick_up         - run model to reach ball, grasp
      POST /api/command/drop            - release gripper, ball falls at current EE
      POST /api/command/drop_in_bucket  - run model to reach bucket, release
      POST /api/reset                   - randomize ball pos, go to idle
      POST /api/set_bucket              - user-set bucket XYZ
      POST /api/set_ball                - user-set ball XYZ
      GET  /api/state                   - current state + ball pos + bucket pos
      GET  /api/scene_image             - render current scene
  - Background thread processes commands asynchronously. Buttons queue commands.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import mujoco
import torch
from fastapi import FastAPI, Request, APIRouter
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from omnibrain.low_level.controller import LowLevelController
from omnibrain.utils.logging import setup_logging
from omnibrain.dashboard import quadruped
from omnibrain.dashboard.perception import redetect


TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Franka scene config
SCENE_XML = Path.home() / "mujoco_menagerie" / "franka_fr3" / "fr3.xml"
CKPT_PATH = Path("checkpoints/low_level_bc_franka_real.pt")
HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# Franka joint range (for safety clipping)
FRANKA_JNT_RANGE = None  # filled at startup from model
ATTACHMENT_SITE_ID = None  # filled at startup


# ====== State ======
@dataclass
class FrankaState:
    """Shared state between the model loop thread and HTTP handlers."""
    # Scene
    model: mujoco.MjModel = None
    data: mujoco.MjData = None
    renderer: mujoco.Renderer = None

    # Ball + bucket positions (world)
    ball_pos: np.ndarray = field(default_factory=lambda: np.array([0.50, 0.00, 0.045]))
    bucket_pos: np.ndarray = field(default_factory=lambda: np.array([0.40, -0.55, 0.0]))

    # State machine
    state: str = "idle"  # idle | holding | task_running
    holding: bool = False  # ball is "grasped" by EE

    # Last action
    last_action: str = ""
    last_result: str = ""

    # Action log (last N entries)
    log: list = field(default_factory=list)

    # Model
    controller: object = None  # LowLevelController
    proprio_dim: int = 14
    subgoal_dim: int = 10
    action_dim: int = 7
    ckpt_name: str = ""
    ckpt_meta: dict = field(default_factory=dict)

    # Lock
    lock: threading.Lock = field(default_factory=threading.Lock)

    # Command queue (commands waiting to be processed)
    cmd_queue: queue.Queue = field(default_factory=queue.Queue)

    # Per-step diagnostics: written by _run_ik_to_target, read by /api/diagnostics
    step_log: list = field(default_factory=list)
    # Origin distance of the most recent target (for failure clustering)
    last_target_dist: float = 0.0


S = FrankaState()  # global shared state
Q = quadruped.QState()  # quadruped (Go2) global state — independent from S


def _ckpt_name() -> str:
    return S.ckpt_name


def _ckpt_meta() -> dict:
    return S.ckpt_meta


# ====== Scene setup ======
def _add_pickplace_objects(spec: mujoco.MjSpec, ball_pos, bucket_pos) -> None:
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2.0, 2.0, 0.1],
        rgba=[0.85, 0.85, 0.85, 1.0],
    )
    # ---- Lighting: fr3.xml ships with no lights, so the scene is dark.
    # Add three lights via the spec (we don't edit the Menagerie XML):
    #   1. Soft hemisphere ambient from above — fills the whole scene.
    #   2. Spotlight aimed at the robot base, ~50cm above — makes the arm pop.
    #   3. Soft fill from the camera side so the bucket and far edge are visible.
    spec.worldbody.add_light(
        name="ambient",
        pos=[0, 0, 3.0],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.55, 0.55, 0.55],
        specular=[0.15, 0.15, 0.15],
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="robot_spot",
        pos=[0.3, 0, 1.5],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_SPOT,
        cutoff=45.0,
        exponent=5.0,
        attenuation=[1.0, 0.05, 0.0],
        diffuse=[0.95, 0.95, 0.95],
        specular=[0.25, 0.25, 0.25],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="fill",
        pos=[1.0, 0.5, 1.0],
        dir=[-0.5, -0.2, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.35, 0.35, 0.40],
        specular=[0.10, 0.10, 0.10],
        castshadow=False,
    )
    ball = spec.worldbody.add_body(name="pickup_ball", mocap=True, pos=list(ball_pos))
    ball.add_geom(
        name="ball_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.04],
        rgba=[1.0, 0.2, 0.2, 1.0],
    )
    bucket = spec.worldbody.add_body(name="bucket", mocap=True, pos=list(bucket_pos))
    # Bucket walls shortened to 4cm so the 4cm-radius ball is fully visible from camera angle.
    # Floor (z=0..0.004), 4 walls (z=0..0.04). Ball center at z=0.045, radius 0.04 -> top at 0.085.
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.10, 0.002], pos=[0, 0, 0.002], rgba=[0.2, 0.4, 1.0, 0.85])
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.002, 0.02], pos=[0, 0.1, 0.02], rgba=[0.2, 0.4, 1.0, 0.85])
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.10, 0.002, 0.02], pos=[0, -0.1, 0.02], rgba=[0.2, 0.4, 1.0, 0.85])
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.10, 0.02], pos=[0.1, 0, 0.02], rgba=[0.2, 0.4, 1.0, 0.85])
    bucket.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, 0.10, 0.02], pos=[-0.1, 0, 0.02], rgba=[0.2, 0.4, 1.0, 0.85])


def _build_scene(ball_pos, bucket_pos):
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    _add_pickplace_objects(spec, ball_pos, bucket_pos)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = HOME_QPOS
    mujoco.mj_forward(model, data)
    return model, data


def _ee_pos() -> np.ndarray:
    return S.data.site_xpos[ATTACHMENT_SITE_ID].copy()


def _set_mocap_ball(pos: np.ndarray) -> None:
    S.data.mocap_pos[0] = pos
    S.data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
    # Also update state-tracking S.ball_pos so /api/state and the UI see the held
    # ball follow the EE in real time. Without this, state reads show the ball
    # stuck at the grasp position even though the render is moving (mocap data
    # was updated, but the dataclass field was not — so the read goes stale).
    S.ball_pos = pos.copy()


# ====== Model loader ======
def _load_model():
    """Load LowLevelController from checkpoint. Tries v3 first (DQ-clipped, best), then v2/v1."""
    candidates = [
        ("checkpoints/low_level_bc_franka_real_v3.pt", 256, 0.20),
        ("checkpoints/low_level_bc_franka_real_v2.pt", 384, 0.15),
        ("checkpoints/low_level_bc_franka_real.pt", 256, 0.1),
    ]
    for path, hidden, dropout in candidates:
        if Path(path).exists():
            ckpt = torch.load(path, weights_only=False, map_location="cpu")
            ctrl = LowLevelController(
                proprio_dim=ckpt["proprio_dim"],
                subgoal_dim=ckpt["subgoal_dim"],
                action_dim=ckpt["action_dim"],
                hidden=ckpt.get("hidden", hidden),
                dropout=ckpt.get("dropout", dropout),
            )
            ctrl.load_state_dict(ckpt["controller"])
            ctrl.eval()
            S.ckpt_name = path
            S.ckpt_meta = {
                "success_rate": ckpt.get("success_rate"),
                "hidden": ckpt.get("hidden", hidden),
                "n_demos": ckpt.get("n_demos"),
            }
            print(f"[dashboard] loaded model: {path} (success_rate={ckpt.get('success_rate', '?')})", flush=True)
            return ctrl, ckpt
    raise RuntimeError("No Franka checkpoint found")


# ====== Model inference loop ======
def _build_subgoal(target_xyz: np.ndarray, primitive: int = 0) -> np.ndarray:
    """Build a 10-dim sub-goal vector matching the model's training format.

    Layout (from train_eval_franka_real.py eval):
      [0] = primitive index
      [1] = target_type index
      [2:5] = target XYZ
      [8] = time_budget / 10
      [9] = done_signal_threshold
    """
    sg = np.zeros(10, dtype=np.float32)
    sg[0] = float(primitive)
    sg[1] = 1.0  # PIXEL_COORDS
    sg[2] = float(target_xyz[0])
    sg[3] = float(target_xyz[1])
    sg[4] = float(target_xyz[2])
    sg[8] = 5.0 / 10.0
    sg[9] = 0.5
    return sg


def _ik_control_step(target_xyz: np.ndarray, k: float = 2.0, damping: float = 0.05, max_dq: float = 0.05) -> np.ndarray:
    """Resolved-rate differential IK step (DLS pseudoinverse).

    Closed-form: error = target - ee, dq = J^T (J J^T + λ²I)^-1 * error.
    Self-correcting: re-measures real EE position via FK every step.
    """
    ee_pos = S.data.site_xpos[ATTACHMENT_SITE_ID].copy()
    err = target_xyz - ee_pos
    J = np.zeros((3, S.model.nv))
    mujoco.mj_jacSite(S.model, S.data, J, None, ATTACHMENT_SITE_ID)
    Jp = J[:, :7]
    JJt = Jp @ Jp.T + (damping ** 2) * np.eye(3)
    try:
        Jinv = Jp.T @ np.linalg.solve(JJt, err)
    except np.linalg.LinAlgError:
        return np.zeros(7, dtype=np.float32)
    dq = np.clip(k * Jinv, -max_dq, max_dq)
    return dq.astype(np.float32)


def _is_pinned(q_after_clip, tol=0.001):
    """Return list of joint indices that are at (or extremely close to) their joint limits."""
    pinned = []
    for j in range(7):
        lo, hi = FRANKA_JNT_RANGE[j]
        if hi > lo:
            if q_after_clip[j] <= lo + tol or q_after_clip[j] >= hi - tol:
                pinned.append(j)
    return pinned


def _run_ik_to_target(target_xyz: np.ndarray, max_steps: int = 200,
                      reach_radius: float = 0.04, step_delay_s: float = 0.10,
                      k: float = 2.0, damping: float = 0.05, max_dq: float = 0.05,
                      phase_name: str = "?") -> tuple[bool, float, str]:
    """Closed-loop resolved-rate IK with per-phase tuning. Pure controller, no learned model.
    Re-measures real EE every step; joint limits clamped after integrate.

    Per-step data logged to S.step_log:
      - step idx, target xyz, ee xyz, dist, pinned joint list, qpos copy

    Per-phase result is appended to S.phase_durations for diagnostic reporting.
    """
    target_dist = float(np.linalg.norm(target_xyz))
    S.last_target_dist = target_dist
    S.step_log.append({"event": "phase_start", "phase": phase_name, "target": target_xyz.tolist(),
                        "target_dist_from_base": target_dist, "max_steps": max_steps})
    t0 = time.time()
    converged_at_step = None
    for step in range(max_steps):
        dq = _ik_control_step(target_xyz, k=k, damping=damping, max_dq=max_dq)
        S.data.qvel[:7] = dq
        mujoco.mj_integratePos(S.model, S.data.qpos, dq, 1.0)
        for j in range(7):
            lo, hi = FRANKA_JNT_RANGE[j]
            if hi > lo:
                S.data.qpos[j] = float(np.clip(S.data.qpos[j], lo, hi))
        qpos_after = S.data.qpos[:7].copy()
        S.data.qvel[:7] = 0.0
        mujoco.mj_forward(S.model, S.data)
        if S.holding:
            _set_mocap_ball(_ee_pos() + np.array([0, 0, 0.05]))
        ee = _ee_pos()
        dist = float(np.linalg.norm(ee - target_xyz))
        pinned = _is_pinned(qpos_after)
        S.step_log.append({
            "step": step,
            "ee": ee.tolist(),
            "dist": dist,
            "pinned": pinned,
            "qpos": qpos_after.tolist(),
            "holding": S.holding,
            "ball_z": float(S.data.mocap_pos[0][2]) if S.model.nmocap > 0 else None,
        })
        if step_delay_s > 0:
            time.sleep(step_delay_s)
        if dist <= reach_radius:
            converged_at_step = step + 1
            break
    wall_time = time.time() - t0
    reached = converged_at_step is not None
    final_step = converged_at_step if reached else max_steps
    # Stash for /api/diagnostics
    if not hasattr(S, "_phase_durations"):
        S._phase_durations = {}
    S._phase_durations[phase_name] = {
        "reached": reached,
        "steps": final_step,
        "wall_time_s": round(wall_time, 3),
        "final_dist": round(dist, 4),
        "step_delay_s": step_delay_s,
    }
    S.step_log.append({"event": "phase_end", "phase": phase_name, "reached": reached,
                        "step": final_step, "dist": dist, "wall_time_s": round(wall_time, 3)})
    if reached:
        return True, dist, f"reached in {final_step} steps ({wall_time:.2f}s)"
    return False, dist, f"timeout, final dist={dist:.3f}m after {wall_time:.2f}s"


def _run_model_to_target(target_xyz: np.ndarray, max_steps: int = 200, ctrl_repeat: int = 5,
                         reach_radius: float = 0.05, step_delay_s: float = 0.04) -> tuple[bool, float, str]:
    """DEPRECATED: model-based closed loop. Kept as the residual baseline per
    the planned architecture (model sits on top of IK). Use _run_ik_to_target
    for the actual control — IK is exact, model is approximation.
    """
    """Run the model in a closed loop until EE reaches target_xyz within reach_radius.

    The model output is interpreted as a joint velocity (dq) per integration step,
    matching the training format from franka_ik_demos.py. We use
    mujoco.mj_integratePos for smooth motion, then clip to joint limits.

    step_delay_s paces the loop so the user can visually follow each model step
    in the rendered scene (5 Hz image polling, ~50 ms per step).

    Model output is clipped to [-1.5, 1.5] rad/step to prevent extrapolation
    outside the training distribution (v2 failure mode).
    """
    DQ_CLIP = 1.5
    sg = _build_subgoal(target_xyz, primitive=0)
    sg_t = torch.from_numpy(sg).unsqueeze(0)

    for step in range(max_steps):
        # Sense: qpos + qvel=0 (training demos always had qvel=0)
        proprio = np.concatenate([S.data.qpos[:7], np.zeros(7, dtype=np.float32)]).astype(np.float32)
        proprio_t = torch.from_numpy(proprio).unsqueeze(0)

        # Act: model outputs joint velocity, clipped to safe range
        with torch.no_grad():
            dq = S.controller(proprio_t, sg_t).squeeze(0).numpy()
        dq = np.clip(dq, -DQ_CLIP, DQ_CLIP)

        # Integrate qpos with the model's velocity
        S.data.qvel[:7] = dq
        mujoco.mj_integratePos(S.model, S.data.qpos, dq, 1.0)

        # Clip to joint limits
        for j in range(7):
            lo, hi = FRANKA_JNT_RANGE[j]
            if hi > lo:
                S.data.qpos[j] = float(np.clip(S.data.qpos[j], lo, hi))
        S.data.qvel[:7] = 0.0
        mujoco.mj_forward(S.model, S.data)

        # Update ball pos if held
        if S.holding:
            _set_mocap_ball(_ee_pos() + np.array([0, 0, 0.05]))

        # Pace: sleep so the user can see each step (~30 Hz render, 50 ms/step)
        if step_delay_s > 0:
            time.sleep(step_delay_s)

        # Check
        ee = _ee_pos()
        dist = float(np.linalg.norm(ee - target_xyz))
        if dist <= reach_radius:
            return True, dist, f"reached in {step+1} steps"
        if step % 30 == 0 and step > 0:
            S.log.append(f"  step={step} ee={ee.round(3).tolist()} target={target_xyz.round(3).tolist()} dist={dist:.3f}")
    return False, dist, f"timeout, final dist={dist:.3f}m"
    """Run the model in a closed loop until EE reaches target_xyz within reach_radius.

    The model output is interpreted as a joint velocity (dq) per integration step,
    matching the training format from franka_ik_demos.py. We use
    mujoco.mj_integratePos for smooth motion, then clip to joint limits.

    step_delay_s paces the loop so the user can visually follow each model step
    in the rendered scene (5 Hz image polling, ~30 ms per step).
    """
    sg = _build_subgoal(target_xyz, primitive=0)
    sg_t = torch.from_numpy(sg).unsqueeze(0)

    for step in range(max_steps):
        # Sense: qpos + qvel=0 (training demos always had qvel=0)
        proprio = np.concatenate([S.data.qpos[:7], np.zeros(7, dtype=np.float32)]).astype(np.float32)
        proprio_t = torch.from_numpy(proprio).unsqueeze(0)

        # Act: model outputs joint velocity
        with torch.no_grad():
            dq = S.controller(proprio_t, sg_t).squeeze(0).numpy()

        # Integrate qpos with the model's velocity
        S.data.qvel[:7] = dq
        mujoco.mj_integratePos(S.model, S.data.qpos, dq, 1.0)

        # Clip to joint limits
        for j in range(7):
            lo, hi = FRANKA_JNT_RANGE[j]
            if hi > lo:
                S.data.qpos[j] = float(np.clip(S.data.qpos[j], lo, hi))
        S.data.qvel[:7] = 0.0
        mujoco.mj_forward(S.model, S.data)

        # Update ball pos if held
        if S.holding:
            _set_mocap_ball(_ee_pos() + np.array([0, 0, 0.05]))

        # Pace: sleep so the user can see each step (~30 Hz render, 30 ms/step)
        if step_delay_s > 0:
            time.sleep(step_delay_s)

        # Check
        ee = _ee_pos()
        dist = float(np.linalg.norm(ee - target_xyz))
        if dist <= reach_radius:
            return True, dist, f"reached in {step+1} steps"
        if step % 30 == 0 and step > 0:
            S.log.append(f"  step={step} ee={ee.round(3).tolist()} target={target_xyz.round(3).tolist()} dist={dist:.3f}")
    return False, dist, f"timeout, final dist={dist:.3f}m"


# ====== State machine transitions ======
def _cmd_pick_up() -> dict:
    """Three-phase pick up: APPROACH (above ball) -> DESCEND (to ball) -> SNAP-TO-EE -> LIFT.
    Per-phase gains: approach = fast+loose, descend = slow+precise, lift = moderate.

    The grasp is fired BEFORE the lift phase (not after) so the ball follows
    the EE up. Ball mocap position is snapped to (EE + 0.05z) at the grasp moment.
    """
    with S.lock:
        if S.state != "idle":
            return {"ok": False, "error": f"cannot pick up from state={S.state}"}
        S.state = "task_running"
        S.last_action = "pick_up"
        ball_pos = S.ball_pos.copy()
        S.step_log = []
    # Path A: redetect ball position right before pick_up. State check already
    # done above so we never overwrite S.ball_pos when the ball is already held.
    try:
        detected = redetect(S.model, S.data, ["red_ball"])
        if detected.get("red_ball") is not None:
            with S.lock:
                xy = detected["red_ball"]
                S.ball_pos = np.array([xy[0], xy[1], 0.045])
                S.data.mocap_pos[0] = S.ball_pos
                S.log.append(
                    f"redetect: ball=[{S.ball_pos[0]:.3f}, {S.ball_pos[1]:.3f}, {S.ball_pos[2]:.3f}]"
                )
            mujoco.mj_forward(S.model, S.data)
    except Exception:
        pass
    # Phase 1: APPROACH — go above the ball. Smaller k + max_dq = more steps
    # = smoother visible motion (avoids the "snap in 4 jumps" feel).
    approach = ball_pos.copy(); approach[2] = max(0.30, ball_pos[2] + 0.25)
    ok1, d1, _ = _run_ik_to_target(approach, max_steps=250, reach_radius=0.04,
                                    k=1.5, damping=0.05, max_dq=0.025, phase_name="approach")
    # Phase 2: DESCEND — to ball level. Even slower for precision (1°/step).
    descend = ball_pos.copy(); descend[2] = max(0.06, ball_pos[2] + 0.01)
    ok2, d2, _ = _run_ik_to_target(descend, max_steps=250, reach_radius=0.04,
                                    k=1.5, damping=0.05, max_dq=0.015, phase_name="descend")
    grasped = ok2 and d2 < 0.05
    # PHASE 2.5: FIRE THE GRASP
    if grasped:
        with S.lock:
            S.holding = True
            ee_now = _ee_pos()
            S.ball_pos = ee_now + np.array([0, 0, 0.05])
            S.data.mocap_pos[0] = S.ball_pos
            S.data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
            # Stash grasp EE pose for the vertical-clear waypoint (preserves x,y).
            ee_at_grasp = ee_now.copy()
            mujoco.mj_forward(S.model, S.data)
    # Phase 3a: VERTICAL CLEAR — straight up from the grasp point. Lifts the held
    # ball well clear of any nearby obstacle (e.g. bucket rim if picking up from a
    # bucket) before any lateral motion. Same x,y as grasp.
    if grasped:
        # Read ball z to know where the held ball is, then clear +25cm above that.
        ball_clear_z = float(S.ball_pos[2]) + 0.25
        clear_target = np.array([ee_at_grasp[0], ee_at_grasp[1], ball_clear_z])
        ok3a, d3a, _ = _run_ik_to_target(clear_target, max_steps=120, reach_radius=0.04,
                                          k=1.5, damping=0.05, max_dq=0.025, phase_name="lift_clear")
    else:
        ok3a, d3a = True, 0.0
    # Phase 3b: TRAVEL to HOME — now safe to move laterally.
    HOME_EE = np.array([0.554, 0.0, 0.625])
    ok3, d3, _ = _run_ik_to_target(HOME_EE, max_steps=250, reach_radius=0.04,
                                    k=1.5, damping=0.05, max_dq=0.025, phase_name="lift_home")
    with S.lock:
        if grasped:
            S.state = "holding"
            S.last_result = f"pick_up: GRASPED at dist={d2:.3f}m, lifted to dist={d3:.3f}m"
        else:
            S.state = "idle"
            S.last_result = f"pick_up: failed to reach ball (approach={d1:.3f}m, descend={d2:.3f}m, lift={d3:.3f}m)"
        S.log.append(S.last_result)
    return {"ok": grasped, "result": S.last_result}


def _cmd_drop() -> dict:
    """Three-phase drop: DESCEND (with ball) -> RELEASE at floor -> LIFT (arm back up).
    After releasing, the arm rises to show clear separation from the ball.
    """
    with S.lock:
        if S.state != "holding":
            return {"ok": False, "error": f"cannot drop from state={S.state}"}
        S.state = "task_running"
        S.last_action = "drop"
        ee_start = _ee_pos()
        S.step_log = []
    # Phase 1: DESCEND to floor. Small max_dq for visible motion.
    target_floor = np.array([ee_start[0], ee_start[1], 0.08])
    ok1, d1, _ = _run_ik_to_target(target_floor, max_steps=250, reach_radius=0.05,
                                    k=1.5, damping=0.05, max_dq=0.020, phase_name="drop_descend")
    # Phase 2: RELEASE — ball at floor, S.holding=False
    with S.lock:
        S.ball_pos = np.array([ee_start[0], ee_start[1], 0.045])
        S.data.mocap_pos[0] = S.ball_pos
        S.data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
        S.holding = False
        # Read EE pose at release point so the vertical-clear waypoint preserves x,y.
        ee_at_release = S.data.site_xpos[ATTACHMENT_SITE_ID].copy()
        mujoco.mj_forward(S.model, S.data)
    # Phase 3a: VERTICAL CLEAR — straight up from the release point to clear any nearby
    # obstacles (ball, floor surface) by 30cm. Same x,y — no lateral sweep.
    FLOOR_CLEAR_Z = 0.08 + 0.30  # 0.38 — well above floor-level clutter.
    clear_target = np.array([ee_at_release[0], ee_at_release[1], FLOOR_CLEAR_Z])
    ok2a, d2a, _ = _run_ik_to_target(clear_target, max_steps=120, reach_radius=0.04,
                                      k=1.5, damping=0.05, max_dq=0.025, phase_name="drop_clear")
    # Phase 3b: TRAVEL to HOME — now safe to move laterally (already well above the floor).
    HOME_EE = np.array([0.554, 0.0, 0.625])
    ok2b, d2b, _ = _run_ik_to_target(HOME_EE, max_steps=250, reach_radius=0.04,
                                      k=1.5, damping=0.05, max_dq=0.025, phase_name="drop_home")
    with S.lock:
        S.state = "idle"
        S.last_result = (f"drop: released at {S.ball_pos.round(3).tolist()}, "
                          f"arm cleared + homed (descend={d1:.3f}m, clear={d2a:.3f}m, home={d2b:.3f}m)")
        S.log.append(S.last_result)
    return {"ok": True, "result": S.last_result}


def _cmd_drop_in_bucket() -> dict:
    """Four-phase drop in bucket: MOVE above -> DESCEND into -> RELEASE -> LIFT arm up."""
    # State check FIRST so we never overwrite the bucket position when the
    # ball isn't actually being held (or when state is otherwise invalid).
    with S.lock:
        if S.state != "holding":
            return {"ok": False, "error": f"cannot drop_in_bucket from state={S.state}"}
        bucket_pos = S.bucket_pos.copy()
    # Path A: redetect bucket position right before drop.
    try:
        detected = redetect(S.model, S.data, ["blue_bucket"])
        if detected.get("blue_bucket") is not None:
            with S.lock:
                xy = detected["blue_bucket"]
                S.bucket_pos = np.array([xy[0], xy[1], 0.0])
                S.data.mocap_pos[1] = S.bucket_pos
                S.log.append(
                    f"redetect: bucket=[{S.bucket_pos[0]:.3f}, {S.bucket_pos[1]:.3f}, {S.bucket_pos[2]:.3f}]"
                )
            mujoco.mj_forward(S.model, S.data)
    except Exception:
        pass
    with S.lock:
        S.state = "task_running"
        S.last_action = "drop_in_bucket"
        bucket_pos = S.bucket_pos.copy()
        S.step_log = []
    # Phase 1: MOVE above the bucket. Small max_dq for smooth motion.
    above = bucket_pos.copy(); above[2] = 0.25
    ok1, d1, _ = _run_ik_to_target(above, max_steps=250, reach_radius=0.06,
                                    k=1.5, damping=0.05, max_dq=0.025, phase_name="bucket_above")
    # Phase 2: DESCEND into bucket. Target z=0.10 — ball at z=0.04 sits
    # half inside the (4cm tall) walls, half visible above the rim.
    into = bucket_pos.copy(); into[2] = 0.10
    ok2, d2, _ = _run_ik_to_target(into, max_steps=250, reach_radius=0.04,
                                    k=1.5, damping=0.05, max_dq=0.015, phase_name="bucket_into")
    # Phase 3: RELEASE — ball at bucket, half above the rim
    with S.lock:
        S.ball_pos = bucket_pos + np.array([0, 0, 0.04])
        S.data.mocap_pos[0] = S.ball_pos
        S.data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
        S.holding = False
        # Read EE pose at release point so the vertical-clear waypoint preserves x,y.
        ee_at_release = S.data.site_xpos[ATTACHMENT_SITE_ID].copy()
        mujoco.mj_forward(S.model, S.data)
    # Phase 4a: VERTICAL CLEAR — straight up from the release point to clear the
    # 4cm bucket rim by 25cm. Same x,y as release — no lateral motion, so the arm
    # does not sweep sideways through the wall.
    BUCKET_RIM_Z = 0.04
    clear_target = np.array([ee_at_release[0], ee_at_release[1], BUCKET_RIM_Z + 0.25])
    ok3a, d3a, _ = _run_ik_to_target(clear_target, max_steps=120, reach_radius=0.04,
                                      k=1.5, damping=0.05, max_dq=0.025, phase_name="bucket_clear")
    # Phase 4b: TRAVEL to HOME — now safe to move laterally (already well above the bucket).
    HOME_EE = np.array([0.554, 0.0, 0.625])
    ok3b, d3b, _ = _run_ik_to_target(HOME_EE, max_steps=250, reach_radius=0.04,
                                      k=1.5, damping=0.05, max_dq=0.025, phase_name="bucket_home")
    with S.lock:
        S.state = "idle"
        if ok1 and ok2 and ok3a and ok3b:
            S.last_result = f"drop_in_bucket: placed + cleared + homed (above={d1:.3f}m, into={d2:.3f}m, clear={d3a:.3f}m, home={d3b:.3f}m)"
        else:
            S.last_result = f"drop_in_bucket: (above={d1:.3f}m, into={d2:.3f}m, clear={d3a:.3f}m, home={d3b:.3f}m)"
        S.log.append(S.last_result)
    return {"ok": ok1 and ok2 and ok3a and ok3b, "result": S.last_result}


def _cmd_reset(randomize_ball: bool = True, bucket_x: Optional[float] = None, bucket_y: Optional[float] = None) -> dict:
    with S.lock:
        S.state = "task_running"
        # Reset arm to home
        S.data.qpos[:7] = HOME_QPOS
        S.data.qvel[:7] = 0.0
        # Randomize ball
        if randomize_ball:
            S.ball_pos = np.array([
                float(np.random.uniform(0.35, 0.65)),
                float(np.random.uniform(-0.25, 0.25)),
                0.045,
            ])
        # Set bucket if provided
        if bucket_x is not None and bucket_y is not None:
            S.bucket_pos = np.array([bucket_x, bucket_y, 0.0])
        # Reset state machine
        S.holding = False
        S.state = "idle"
        S.last_action = "reset"
        S.last_result = f"reset: ball={S.ball_pos.round(3).tolist()} bucket={S.bucket_pos.round(3).tolist()}"
        S.log = [S.last_result]
        # Update both mocap bodies
        S.data.mocap_pos[0] = S.ball_pos
        S.data.mocap_quat[0] = [1.0, 0.0, 0.0, 0.0]
        S.data.mocap_pos[1] = S.bucket_pos
        S.data.mocap_quat[1] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(S.model, S.data)
    return {"ok": True, "result": S.last_result, "ball_pos": S.ball_pos.tolist(), "bucket_pos": S.bucket_pos.tolist()}


# _rebuild_scene is no longer needed — bucket is mocap, moved via data.mocap_pos[1]


# ====== Async command processing ======
def _process_command(cmd: dict) -> dict:
    """Run a command. Called from the background thread."""
    name = cmd.get("name")
    try:
        if name == "pick_up":
            return _cmd_pick_up()
        elif name == "drop":
            return _cmd_drop()
        elif name == "drop_in_bucket":
            return _cmd_drop_in_bucket()
        elif name == "reset":
            return _cmd_reset(
                randomize_ball=cmd.get("randomize_ball", True),
                bucket_x=cmd.get("bucket_x"),
                bucket_y=cmd.get("bucket_y"),
            )
        else:
            return {"ok": False, "error": f"unknown command {name!r}"}
    except Exception as e:
        import traceback
        traceback.print_exc()
        with S.lock:
            S.state = "idle" if S.state == "task_running" else S.state
            S.last_result = f"{name}: ERROR {e}"
        return {"ok": False, "error": str(e)}


def _task_running_lock_check_fn() -> bool:
    return S.state == "task_running"


# Replace placeholder
S.task_running_lock_check = _task_running_lock_check_fn


def _command_worker():
    """Background thread: process commands from the queue."""
    while True:
        try:
            cmd, fut = S.cmd_queue.get()
            result = _process_command(cmd)
            fut.set_result(result)
        except Exception as e:
            try:
                fut.set_result({"ok": False, "error": str(e)})
            except Exception:
                pass


_worker_thread = None


def _start_worker():
    global _worker_thread
    _worker_thread = threading.Thread(target=_command_worker, daemon=True)
    _worker_thread.start()


# ====== Quadruped command worker (independent from Franka) ======
def _quadruped_command_worker():
    """Process quadruped commands from Q.cmd_queue. Runs in its own thread."""
    while True:
        try:
            cmd, fut = Q.cmd_queue.get()
            name = cmd.get("name")
            try:
                if name == "start":
                    res = quadruped.q_action_start(Q)
                elif name == "reset":
                    res = quadruped.q_action_reset(Q)
                else:
                    res = {"ok": False, "error": f"unknown command {name!r}"}
            except Exception as e:
                import traceback
                traceback.print_exc()
                with Q.lock:
                    Q.state = "idle" if Q.state not in ("idle", "belly_down") else Q.state
                    Q.last_result = f"{name}: ERROR {e}"
                    Q.log.append(Q.last_result)
                res = {"ok": False, "error": str(e)}
            fut.set_result(res)
        except Exception:
            pass


_quadruped_worker_thread = None


def _start_quadruped_worker():
    global _quadruped_worker_thread
    _quadruped_worker_thread = threading.Thread(target=_quadruped_command_worker, daemon=True)
    _quadruped_worker_thread.start()


def _enqueue_quadruped_command(name: str) -> dict:
    """Submit a quadruped command; return immediately with a job id."""
    job_id = str(int(time.time() * 1000))
    result_holder = {"done": False, "result": None, "job_id": job_id}

    class FakeFuture:
        def set_result(self, r):
            result_holder["result"] = r
            result_holder["done"] = True

    Q.cmd_queue.put(({"name": name}, FakeFuture()))
    return {"accepted": True, "job_id": job_id, "result": result_holder["result"]}


def _enqueue_command(cmd: dict) -> dict:
    """Submit a command to the worker. Return immediately with the job id.

    Does NOT wait for the worker — that would block the asyncio event loop
    and prevent the polling endpoint from serving intermediate frames.
    The worker thread sets the result on S.last_result and appends to S.log
    when done. The frontend polls /api/state to see when the command finishes
    and what the result was.
    """
    job_id = str(int(time.time() * 1000))
    result_holder = {"done": False, "result": None, "job_id": job_id}

    class FakeFuture:
        def set_result(self, r):
            # NOTE: S.log.append is done by the _cmd_* worker, not here.
            # This setter only caches the result for the HTTP response — DO NOT log.
            result_holder["result"] = r
            result_holder["done"] = True

    S.cmd_queue.put((cmd, FakeFuture()))
    return {"accepted": True, "job_id": job_id, "result": result_holder["result"]}


# ====== HTTP ======
def _encode_png(rgb_array: np.ndarray) -> bytes:
    from PIL import Image
    h, w, c = rgb_array.shape
    if c == 4:
        rgb_array = rgb_array[:, :, :3]
    img = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_app() -> FastAPI:
    app = FastAPI(title="Omnibrain Dashboard Hub", version="0.3")
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    setup_logging(run_name="dashboard_hub")

    # ----- Robot dashboards: namespaced under /<robot_name>/ so future robots
    # ----- can be added at /<their_name>/ without clashing.
    franka_router = APIRouter(prefix="/franka")
    quadruped_router = APIRouter(prefix="/quadruped")
    app.mount("/franka/static", StaticFiles(directory=str(STATIC_DIR)), name="franka_static")

    @app.get("/", response_class=HTMLResponse)
    async def hub_index(request: Request):
        """Landing page linking to all robot dashboards."""
        return templates.TemplateResponse(
            request, "index.html",
            {"title": "Omnibrain Dashboard Hub"},
        )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.on_event("startup")
    async def _startup():
        global ATTACHMENT_SITE_ID, FRANKA_JNT_RANGE
        S.controller, _ = _load_model()
        S.model, S.data = _build_scene(S.ball_pos, S.bucket_pos)
        S.renderer = mujoco.Renderer(S.model, height=480, width=640)
        ATTACHMENT_SITE_ID = mujoco.mj_name2id(S.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        FRANKA_JNT_RANGE = S.model.jnt_range.copy()
        _start_worker()
        # Initialize both mocap bodies
        S.data.mocap_pos[0] = S.ball_pos
        S.data.mocap_pos[1] = S.bucket_pos
        mujoco.mj_forward(S.model, S.data)
        print(f"[dashboard] scene built: ball={S.ball_pos.round(3).tolist()} bucket={S.bucket_pos.round(3).tolist()}", flush=True)
        print(f"[dashboard] attachment_site_id={ATTACHMENT_SITE_ID}", flush=True)
        print(f"[dashboard] nmocap={S.model.nmocap}", flush=True)

        # ----- Path A: initial camera-based detection at startup. Detected
        # ball/bucket coords overwrite the dataclass defaults; rejected if
        # outside workspace. Caller's renderer is never touched.
        try:
            detected = redetect(S.model, S.data, ["red_ball", "blue_bucket"])
            with S.lock:
                if detected.get("red_ball") is not None:
                    xy = detected["red_ball"]
                    S.ball_pos = np.array([xy[0], xy[1], 0.045])
                    S.data.mocap_pos[0] = S.ball_pos
                if detected.get("blue_bucket") is not None:
                    xy = detected["blue_bucket"]
                    S.bucket_pos = np.array([xy[0], xy[1], 0.0])
                    S.data.mocap_pos[1] = S.bucket_pos
                S.log.append(
                    f"detect: ball=[{S.ball_pos[0]:.3f}, {S.ball_pos[1]:.3f}, {S.ball_pos[2]:.3f}] "
                    f"bucket=[{S.bucket_pos[0]:.3f}, {S.bucket_pos[1]:.3f}, {S.bucket_pos[2]:.3f}]"
                )
            mujoco.mj_forward(S.model, S.data)
            print(f"[perception] startup: red_ball={detected.get('red_ball')} blue_bucket={detected.get('blue_bucket')}", flush=True)
        except Exception as e:
            print(f"[perception] startup detect failed: {e}", flush=True)

        # ----- Quadruped (Unitree Go2) initialization -----
        Q.model, Q.data = quadruped.build_scene()
        # Larger render so the Go2 is clearly visible (no grasshopper effect).
        Q.renderer = mujoco.Renderer(Q.model, height=720, width=1280)
        print(f"[quadruped] scene built: start={quadruped.START_XY} finish={quadruped.FINISH_XY}", flush=True)
        # Path A: detect BOTH drums at startup so the patrol loop can always
        # pick the further one. Uses the quadruped's scene_image camera config
        # (azimuth 90, distance 4.5, lookat midpoint of the two drums).
        try:
            quad_cam_cfg = {
                "azimuth": 90.0,
                "elevation": -20.0,
                "distance": 4.5,
                "lookat": [
                    (quadruped.START_DRUM[0] + quadruped.FINISH_DRUM[0]) / 2.0,
                    (quadruped.START_DRUM[1] + quadruped.FINISH_DRUM[1]) / 2.0,
                    0.4,
                ],
            }
            detected = redetect(
                Q.model, Q.data, ["red_drum", "green_drum"], camera_config=quad_cam_cfg
            )
            with Q.lock:
                if detected.get("red_drum") is not None:
                    Q.red_drum_xy = (float(detected["red_drum"][0]), float(detected["red_drum"][1]))
                if detected.get("green_drum") is not None:
                    Q.green_drum_xy = (float(detected["green_drum"][0]), float(detected["green_drum"][1]))
                # Pick the further from current base as the first target.
                bx, by = float(Q.base_pos[0]), float(Q.base_pos[1])
                red = Q.red_drum_xy
                green = Q.green_drum_xy
                if red is not None and green is not None:
                    import math as _m
                    d_red = _m.hypot(red[0] - bx, red[1] - by)
                    d_green = _m.hypot(green[0] - bx, green[1] - by)
                    Q.target_xy = red if d_red > d_green else green
                elif red is not None:
                    Q.target_xy = red
                elif green is not None:
                    Q.target_xy = green
                else:
                    Q.target_xy = None
                Q.log.append(
                    f"detect: red_drum={Q.red_drum_xy} green_drum={Q.green_drum_xy} "
                    f"-> first target={Q.target_xy}"
                )
            # Also log via the proper logger.
            _log = logging.getLogger("omnibrain")
            _log.info(
                f"[quadruped.perception] startup detect: "
                f"red={Q.red_drum_xy} green={Q.green_drum_xy} -> first_target={Q.target_xy}"
            )
            print(
                f"[quadruped] startup detect: red={Q.red_drum_xy} green={Q.green_drum_xy} "
                f"-> first_target={Q.target_xy}",
                flush=True,
            )
        except Exception as e:
            logging.getLogger("omnibrain").error(f"[quadruped.perception] detect failed: {e}")
            print(f"[quadruped] startup detect failed: {e}", flush=True)
        _start_quadruped_worker()

    @franka_router.get("/", response_class=HTMLResponse)
    async def franka_index(request: Request):
        return templates.TemplateResponse(
            request, "franka.html",
            {"title": "Franka — Real Model Inference"},
        )

    @franka_router.get("/api/state")
    async def get_state():
        with S.lock:
            return {
                "state": S.state,
                "holding": S.holding,
                "ball_pos": S.ball_pos.tolist(),
                "bucket_pos": S.bucket_pos.tolist(),
                "ee_pos": _ee_pos().tolist(),
                "last_action": S.last_action,
                "last_result": S.last_result,
                "log": S.log[-15:],
                "ckpt": _ckpt_name(),
                "success_rate": _ckpt_meta().get("success_rate"),
                "hidden": _ckpt_meta().get("hidden"),
                "n_demos": _ckpt_meta().get("n_demos"),
                "last_target_dist": S.last_target_dist,
            }

    @franka_router.get("/api/diagnostics")
    async def get_diagnostics():
        """Return the per-step log + per-phase summary from the most recent command."""
        with S.lock:
            return {
                "step_log": S.step_log[-300:],
                "last_target_dist": S.last_target_dist,
                "phase_durations": getattr(S, "_phase_durations", {}),
            }

    @franka_router.post("/api/diagnostics/clear")
    async def clear_diagnostics():
        with S.lock:
            S.step_log = []
        return {"ok": True}

    @franka_router.get("/api/scene_image")
    async def scene_image():
        with S.lock:
            cam = mujoco.MjvCamera()
            cam.azimuth = 140.0
            cam.elevation = -20.0
            cam.distance = 2.4
            # Camera lookat: weighted midpoint of Franka base (origin), ball,
            # and bucket, so all three stay in frame.
            cx = (0.0 + S.ball_pos[0] + S.bucket_pos[0]) / 3.0
            cy = (0.0 + S.ball_pos[1] + S.bucket_pos[1]) / 3.0
            cz = 0.45
            cam.lookat[:] = [cx, cy, cz]
            try:
                S.renderer.update_scene(S.data, camera=cam)
                rgb = S.renderer.render()
            except Exception as e:
                return Response(content=f"render error: {e}".encode(), status_code=500)
            png = _encode_png(rgb)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @franka_router.post("/api/command/pick_up")
    async def cmd_pick_up():
        return _enqueue_command({"name": "pick_up"})

    @franka_router.post("/api/command/drop")
    async def cmd_drop():
        return _enqueue_command({"name": "drop"})

    @franka_router.post("/api/command/drop_in_bucket")
    async def cmd_drop_in_bucket():
        return _enqueue_command({"name": "drop_in_bucket"})

    @franka_router.post("/api/reset")
    async def cmd_reset(request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        return _enqueue_command({
            "name": "reset",
            "randomize_ball": body.get("randomize_ball", True),
            "bucket_x": body.get("bucket_x"),
            "bucket_y": body.get("bucket_y"),
        })

    @franka_router.post("/api/command/reset")
    async def cmd_reset_alias(request: Request):
        # alias so the HTML can use the same URL pattern as other commands
        return await cmd_reset(request)

    @franka_router.post("/api/set_bucket")
    async def set_bucket(request: Request):
        body = await request.json()
        # Clamp to slider range so bucket stays in camera frame
        x = max(0.20, min(0.70, float(body.get("x", S.bucket_pos[0]))))
        y = max(-0.50, min(0.05, float(body.get("y", S.bucket_pos[1]))))
        return _enqueue_command({"name": "reset", "randomize_ball": False, "bucket_x": x, "bucket_y": y})

    @franka_router.get("/healthz")
    async def franka_healthz():
        return {"status": "ok", "robot": "franka", "state": S.state, "ckpt": str(CKPT_PATH)}

    # Mount the Franka router (all its routes get prefixed with /franka).
    app.include_router(franka_router)

    # ====== Quadruped (Go2) routes ======
    @quadruped_router.get("/", response_class=HTMLResponse)
    async def quadruped_index(request: Request):
        return templates.TemplateResponse(
            request, "quadruped.html",
            {"title": "Quadruped (Go2) — Zigzag Line Follower"},
        )

    @quadruped_router.get("/api/state")
    async def q_get_state():
        with Q.lock:
            return {
                "robot": "quadruped",
                "model": "unitree_go2",
                "state": Q.state,
                "base_pos": Q.base_pos.tolist(),
                "base_yaw": Q.base_yaw,
                "facing_forward": Q.facing_forward,
                "on_belly": Q.on_belly,
                "target_xy": Q.target_xy,
                "red_drum_xy": Q.red_drum_xy,
                "green_drum_xy": Q.green_drum_xy,
                "step_count": Q.step_count,
                "last_action": Q.last_action,
                "last_result": Q.last_result,
                "log": Q.log[-15:],
                "start_xy": list(quadruped.START_XY),
                "finish_xy": list(quadruped.FINISH_XY),
                "start_drum": list(quadruped.START_DRUM),
                "finish_drum": list(quadruped.FINISH_DRUM),
                "waypoints": [list(w) for w in quadruped.ZIGZAG_WAYPOINTS],
            }

    @quadruped_router.get("/api/scene_image")
    async def q_scene_image():
        with Q.lock:
            cam = mujoco.MjvCamera()
            cam.azimuth = 90.0
            cam.elevation = -20.0
            cam.distance = 4.5
            # Lookat the midpoint between the two drums so both frame the scene.
            cx = (quadruped.START_DRUM[0] + quadruped.FINISH_DRUM[0]) / 2.0
            cy = (quadruped.START_DRUM[1] + quadruped.FINISH_DRUM[1]) / 2.0
            cz = 0.4  # lookat low so the camera tilts down at the track
            cam.lookat[:] = [cx, cy, cz]
            try:
                Q.renderer.update_scene(Q.data, camera=cam)
                rgb = Q.renderer.render()
            except Exception as e:
                return Response(content=f"render error: {e}".encode(), status_code=500)
            png = _encode_png(rgb)
        return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @quadruped_router.post("/api/command/start")
    async def q_cmd_start():
        return _enqueue_quadruped_command("start")

    @quadruped_router.post("/api/command/reset")
    async def q_cmd_reset():
        """Force reset. Sets the interrupt flags directly (bypasses the worker
        queue) so the running walk loop notices within one step (~50ms) and
        the patrol loop does the actual snap-to-start.
        """
        with Q.lock:
            was_running = Q.state in ("walking", "lying_down", "belly_down", "standing_up")
            if was_running:
                Q.reset_pending = True
                Q.state = "resetting"
                Q.last_action = "reset"
            else:
                # Idle — do the reset inline so it takes effect immediately.
                quadruped.q_action_reset(Q)
        return {"ok": True, "result": "reset triggered" + (" (patrol will snap on next walk step)" if was_running else "")}

    @quadruped_router.get("/healthz")
    async def q_healthz():
        return {"status": "ok", "robot": "quadruped", "model": "unitree_go2", "state": Q.state}

    app.include_router(quadruped_router)

    return app


app = create_app()


def main():
    import uvicorn
    uvicorn.run("omnibrain.dashboard.app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()


