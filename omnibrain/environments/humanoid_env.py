"""Humanoid env (Bin 4). Phase 2 implementation.

Loads Unitree H1 from Menagerie if available; falls back to a 4-link planar
biped (2 legs × 2 joints) for smoke testing anywhere.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from omnibrain.environments.base_env import OmnibrainBaseEnv
from omnibrain.evaluation.metrics import navigate_success


# 4-link planar biped (2 legs × 2 joints): hip + knee each
_FALLBACK_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="2 2 0.1" rgba=".9 .9 .9 1" pos="0 0 0"/>
    <body name="torso" pos="0 0 1.0">
      <joint name="hip_y" type="hinge" axis="0 1 0" limited="true" range="-1.0 1.0"/>
      <joint name="hip_z" type="hinge" axis="1 0 0" limited="true" range="-0.5 0.5"/>
      <geom type="capsule" size="0.08" fromto="0 0 0  0 -0.2 0" rgba=".5 .5 .5 1"/>
      <body name="right_leg" pos="0 -0.1 -0.3">
        <joint name="r_hip" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5"/>
        <joint name="r_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.04" fromto="0 0 0  0 0 -0.4" rgba=".7 .3 .3 1"/>
        <body name="r_shin" pos="0 0 -0.4">
          <joint name="r_ankle" type="hinge" axis="0 1 0" limited="true" range="-0.5 0.5"/>
          <geom type="capsule" size="0.03" fromto="0 0 0  0 0 -0.4" rgba=".9 .3 .3 1"/>
          <site name="r_foot" pos="0 0 -0.4" size="0.03" rgba="1 0 0 1"/>
        </body>
      </body>
      <body name="left_leg" pos="0 0.1 -0.3">
        <joint name="l_hip" type="hinge" axis="0 1 0" limited="true" range="-1.5 1.5"/>
        <joint name="l_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.04" fromto="0 0 0  0 0 -0.4" rgba=".3 .3 .7 1"/>
        <body name="l_shin" pos="0 0 -0.4">
          <joint name="l_ankle" type="hinge" axis="0 1 0" limited="true" range="-0.5 0.5"/>
          <geom type="capsule" size="0.03" fromto="0 0 0  0 0 -0.4" rgba=".3 .3 .9 1"/>
          <site name="l_foot" pos="0 0 -0.4" size="0.03" rgba="0 0 1 1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="r_hip"   ctrlrange="-50 50" gear="1"/>
    <motor joint="r_knee"  ctrlrange="-50 50" gear="1"/>
    <motor joint="r_ankle" ctrlrange="-50 50" gear="1"/>
    <motor joint="l_hip"   ctrlrange="-50 50" gear="1"/>
    <motor joint="l_knee"  ctrlrange="-50 50" gear="1"/>
    <motor joint="l_ankle" ctrlrange="-50 50" gear="1"/>
  </actuator>
</mujoco>
"""


class HumanoidWalkEnv(OmnibrainBaseEnv):
    """Bipedal locomotion task. Target = forward distance.

    Tasks: walk forward N meters. Bin 4.
    """

    def __init__(self, target_distance: float = 1.0, **kwargs):
        self.target_distance = target_distance
        super().__init__(max_episode_steps=500, **kwargs)

    def _build_scene(self):
        candidates = [
            Path.home() / "mujoco_menagerie" / "unitree_h1" / "h1.xml",
            Path("C:/mujoco_menagerie/unitree_h1/h1.xml"),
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

    def _reward(self, action):
        torso_x = float(self.data.xpos[1][0])
        progress = torso_x / max(self.target_distance, 1e-3)
        return -abs(progress - 1.0)  # reward = 1 - abs(progress-1)

    def _terminated(self):
        torso_x = float(self.data.xpos[1][0])
        return torso_x >= self.target_distance

    def _get_obs(self):
        prop = np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)
        return {
            "proprioception": prop,
            "torso_x": np.array([float(self.data.xpos[1][0])], dtype=np.float32),
        }


__all__ = ["HumanoidWalkEnv"]