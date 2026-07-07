"""Franka Panda reach task (Bin 1, per spec §5.3).

Implements the simplest task from spec §4.1 — the v1 baseline end-effector
reach. This is what the smoke test uses. Other arm bodies (UR5, etc.) follow
the same pattern; they're config swaps in `configs/`.

The Franka model is loaded from MuJoCo Menagerie, which is the recommended
source per spec §5.3. If the model isn't available locally, the env falls back
to a tiny built-in 2-link reach arm so the smoke test can still run.

Why fallback: the smoke test should pass on any machine, including one
without the Menagerie clone. Full Franka testing is the Month-1 deliverable,
not the smoke test.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from omnibrain.evaluation.metrics import reach_success
from omnibrain.environments.base_env import OmnibrainBaseEnv


# Fallback 2-link planar reach arm. 2 joints; reach target in plane.
#
# KINEMATIC MODE for the fallback: action directly drives joint positions
# via MuJoCo's position actuator with high kp + high joint damping, plus
# an explicit smoothing pass in step() to keep dynamics numerically stable.
# This lets the BC smoke test converge without wrestling MuJoCo's integrator.
#
# Real Franka (from Menagerie) uses full physics + gravity. The fallback
# stays kinematic so anyone can run the smoke test on any machine.
_FALLBACK_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="2 2 0.1" rgba=".9 .9 .9 1" pos="0 0 0"/>
    <body name="base" pos="0 0 0">
      <joint name="shoulder" type="hinge" axis="0 1 0" limited="true" range="-180 180" damping="20.0"/>
      <geom type="capsule" size="0.05" fromto="0 0 0  0.4 0 0" rgba=".7 .7 .7 1"/>
      <body name="upper" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0" limited="true" range="-143 143" damping="20.0"/>
        <geom type="capsule" size="0.04" fromto="0 0 0  0.35 0 0" rgba=".8 .8 .2 1"/>
        <site name="ee" pos="0.35 0 0" size="0.02" rgba="1 0 0 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="shoulder" ctrlrange="-3.14 3.14" kp="200" kv="50"/>
    <position joint="elbow"   ctrlrange="-2.5 2.5" kp="200" kv="50"/>
  </actuator>
</mujoco>
"""


class FrankaReachEnv(OmnibrainBaseEnv):
    """Reach task with a 2-link arm. Loads real Franka if Menagerie present,
    else uses built-in 2-link arm so the smoke test runs anywhere.

    Set `force_fallback=True` to always use the kinematic 2-link arm even if
    Menagerie is available. This is useful for smoke tests + scripted demos
    where you want a deterministic, simple action space.

    Action: joint position targets (in joint space).
    Observation: dict with `proprioception` (qpos + qvel) and `image` (None unless rendered).
    Reward: dense negative distance to target + bonus on success.
    Terminated: end-effector within tol of target for one step.
    Truncated: episode length budget.
    """

    SUCCESS_TOL_CM = 5.0
    MAX_EPISODE_STEPS = 200

    def __init__(
        self,
        target_xyz=(0.5, 0.0, 0.3),
        success_tol_cm: float = SUCCESS_TOL_CM,
        force_fallback: bool = False,
        **kwargs,
    ):
        self.target_xyz = np.asarray(target_xyz, dtype=np.float64)
        self.success_tol_cm = success_tol_cm
        self._force_fallback = force_fallback
        super().__init__(max_episode_steps=self.MAX_EPISODE_STEPS, **kwargs)

    def _build_scene(self):
        # Try MuJoCo Menagerie Franka first; fall back to 2-link arm.
        # `force_fallback=True` skips Menagerie entirely (used by smoke tests).
        if not self._force_fallback:
            menagerie_paths = [
                Path.home() / "mujoco_menagerie" / "franka_fr3" / "fr3.xml",
                Path.home() / "mujoco_menagerie" / "franka_panda" / "panda.xml",
                Path("C:/mujoco_menagerie/franka_fr3/fr3.xml"),
            ]
            for p in menagerie_paths:
                if p.exists():
                    try:
                        self.model = mujoco.MjModel.from_xml_path(str(p))
                        self.data = mujoco.MjData(self.model)
                        self._using_fallback = False
                        self._kinematic_override = False
                        return self._finish_build()
                    except Exception:
                        continue
        # Fallback: kinematic 2-link arm
        self.model = mujoco.MjModel.from_xml_string(_FALLBACK_XML)
        self.data = mujoco.MjData(self.model)
        self._using_fallback = True
        self._kinematic_override = True
        return self._finish_build()

    def _finish_build(self):
        n_joints = int(self.model.nu)
        if self._using_fallback:
            lows = self.model.actuator_ctrlrange[:, 0]
            highs = self.model.actuator_ctrlrange[:, 1]
            self.action_space = spaces.Box(
                low=lows.astype(np.float32),
                high=highs.astype(np.float32),
                shape=(n_joints,),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(n_joints,), dtype=np.float32
            )
        self._target_xyz = self.target_xyz.copy()

    def _init_to_safe_state(self):
        """For Menagerie models, the initial qpos=0 may violate joint limits.

        Snap to keyframe 0 if available, which is the model's home pose.
        """
        if self._using_fallback:
            return  # fallback's qpos=0 is always in range
        if self.model.nkey > 0:
            self.data.qpos[:] = self.model.key_qpos[0]
            self.data.qvel[:] = 0.0
            import mujoco as _mj
            _mj.mj_forward(self.model, self.data)

    def _reward(self, action):
        ee = self._end_effector_xyz()
        dist = float(np.linalg.norm(ee - self._target_xyz))
        return -dist + (1.0 if dist <= (self.success_tol_cm / 100.0) else 0.0)

    def _terminated(self):
        ee = self._end_effector_xyz()
        return reach_success(tuple(ee), tuple(self._target_xyz), tol_cm=self.success_tol_cm)

    def _end_effector_xyz(self) -> np.ndarray:
        # If a site named 'ee' exists, use it. Otherwise use last body xpos.
        try:
            ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")
            if ee_id >= 0:
                return self.data.site_xpos[ee_id].copy()
        except Exception:
            pass
        # Fallback: just xpos of last body
        return self.data.xpos[-1].copy()

    def _get_obs(self):
        prop = np.concatenate(
            [self.data.qpos, self.data.qvel]
        ).astype(np.float32)
        return {
            "proprioception": prop,
            "target_xyz": self._target_xyz.astype(np.float32),
            "ee_xyz": self._end_effector_xyz().astype(np.float32),
        }


__all__ = ["FrankaReachEnv"]
