"""Mobile manipulator env (Bin 5). Phase 2 implementation.

Loads Fetch robot from Menagerie if available; falls back to a planar
2-wheel base + 2-link arm for smoke testing.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from omnibrain.environments.base_env import OmnibrainBaseEnv
from omnibrain.evaluation.metrics import reach_success


_FALLBACK_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="3 3 0.1" rgba=".9 .9 .9 1" pos="0 0 0"/>
    <body name="base" pos="0 0 0.15">
      <joint name="base_x" type="hinge" axis="0 1 0" limited="true" range="-3.14 3.14"/>
      <joint name="base_y" type="hinge" axis="0 1 0" limited="true" range="-3.14 3.14"/>
      <geom type="cylinder" size="0.2 0.05" rgba=".5 .5 .5 1"/>
      <body name="arm" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 1 0" limited="true" range="-3.14 3.14"/>
        <joint name="elbow" type="hinge" axis="0 1 0" limited="true" range="-2.5 2.5"/>
        <geom type="capsule" size="0.04" fromto="0 0 0  0.3 0 0" rgba=".7 .7 .3 1"/>
        <body name="forearm" pos="0.3 0 0">
          <joint name="wrist" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5"/>
          <geom type="capsule" size="0.03" fromto="0 0 0  0.25 0 0" rgba=".9 .7 .3 1"/>
          <site name="ee" pos="0.25 0 0" size="0.03" rgba="1 0 0 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="base_x"   ctrlrange="-30 30" gear="1"/>
    <motor joint="base_y"   ctrlrange="-30 30" gear="1"/>
    <motor joint="shoulder" ctrlrange="-30 30" gear="1"/>
    <motor joint="elbow"    ctrlrange="-30 30" gear="1"/>
    <motor joint="wrist"    ctrlrange="-30 30" gear="1"/>
  </actuator>
</mujoco>
"""


class MobileManipulatorReachEnv(OmnibrainBaseEnv):
    """Combined navigation + reaching. Bin 5."""

    def __init__(self, target_xyz=(0.5, 0.0, 0.3), **kwargs):
        self.target_xyz = np.asarray(target_xyz, dtype=np.float64)
        super().__init__(max_episode_steps=400, **kwargs)

    def _build_scene(self):
        candidates = [
            Path.home() / "mujoco_menagerie" / "fetch" / "fetch.xml",
            Path("C:/mujoco_menagerie/fetch/fetch.xml"),
        ]
        loaded = False
        for p in candidates:
            if p.exists():
                try:
                    self.model = mujoco.MjModel.from_xml_path(str(p))
                    self.data = mujoco.MjData(self.model)
                    loaded = True
                    self._using_fallback = False
                    break
                except Exception:
                    continue
        if not loaded:
            self.model = mujoco.MjModel.from_xml_string(_FALLBACK_XML)
            self.data = mujoco.MjData(self.model)
            self._using_fallback = True
        n = int(self.model.nu)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n,), dtype=np.float32)

    def _ee_xyz(self) -> np.ndarray:
        try:
            ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")
            if ee_id >= 0:
                return self.data.site_xpos[ee_id].copy()
        except Exception:
            pass
        return self.data.xpos[-1].copy()

    def _reward(self, action):
        ee = self._ee_xyz()
        dist = float(np.linalg.norm(ee - self.target_xyz))
        return -dist + (1.0 if dist <= 0.05 else 0.0)

    def _terminated(self):
        ee = self._ee_xyz()
        return reach_success(tuple(ee), tuple(self.target_xyz), tol_cm=5.0)

    def _get_obs(self):
        prop = np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)
        return {
            "proprioception": prop,
            "ee_xyz": self._ee_xyz().astype(np.float32),
            "target_xyz": self.target_xyz.astype(np.float32),
        }


__all__ = ["MobileManipulatorReachEnv"]