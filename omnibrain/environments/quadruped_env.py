"""Quadruped env (Bin 2). Phase 2 implementation.

Loads Unitree Go1 from Menagerie if available; falls back to a planar 4-leg
quadruped (8 joints) for smoke testing anywhere.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from omnibrain.environments.base_env import OmnibrainBaseEnv
from omnibrain.evaluation.metrics import navigate_success


_FALLBACK_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="plane" size="3 3 0.1" rgba=".9 .9 .9 1" pos="0 0 0"/>
    <body name="torso" pos="0 0 0.4">
      <joint name="torso_x" type="hinge" axis="1 0 0" limited="true" range="-0.2 0.2"/>
      <joint name="torso_z" type="hinge" axis="0 1 0" limited="true" range="-0.2 0.2"/>
      <geom type="box" size="0.3 0.2 0.05" rgba=".5 .5 .5 1"/>
      <body name="fr" pos="0.25 -0.18 0">
        <joint name="fr_hip" type="hinge" axis="0 1 0" limited="true" range="-1.0 1.0"/>
        <joint name="fr_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.025" fromto="0 0 0  0 0 -0.3" rgba=".7 .3 .3 1"/>
        <site name="fr_foot" pos="0 0 -0.3" size="0.025" rgba="1 0 0 1"/>
      </body>
      <body name="fl" pos="0.25 0.18 0">
        <joint name="fl_hip" type="hinge" axis="0 1 0" limited="true" range="-1.0 1.0"/>
        <joint name="fl_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.025" fromto="0 0 0  0 0 -0.3" rgba=".3 .3 .7 1"/>
        <site name="fl_foot" pos="0 0 -0.3" size="0.025" rgba="0 0 1 1"/>
      </body>
      <body name="rr" pos="-0.25 -0.18 0">
        <joint name="rr_hip" type="hinge" axis="0 1 0" limited="true" range="-1.0 1.0"/>
        <joint name="rr_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.025" fromto="0 0 0  0 0 -0.3" rgba=".7 .7 .3 1"/>
        <site name="rr_foot" pos="0 0 -0.3" size="0.025" rgba="1 1 0 1"/>
      </body>
      <body name="rl" pos="-0.25 0.18 0">
        <joint name="rl_hip" type="hinge" axis="0 1 0" limited="true" range="-1.0 1.0"/>
        <joint name="rl_knee" type="hinge" axis="0 1 0" limited="true" range="0 1.5"/>
        <geom type="capsule" size="0.025" fromto="0 0 0  0 0 -0.3" rgba=".3 .7 .3 1"/>
        <site name="rl_foot" pos="0 0 -0.3" size="0.025" rgba="0 1 0 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="fr_hip"  ctrlrange="-30 30" gear="1"/>
    <motor joint="fr_knee" ctrlrange="-30 30" gear="1"/>
    <motor joint="fl_hip"  ctrlrange="-30 30" gear="1"/>
    <motor joint="fl_knee" ctrlrange="-30 30" gear="1"/>
    <motor joint="rr_hip"  ctrlrange="-30 30" gear="1"/>
    <motor joint="rr_knee" ctrlrange="-30 30" gear="1"/>
    <motor joint="rl_hip"  ctrlrange="-30 30" gear="1"/>
    <motor joint="rl_knee" ctrlrange="-30 30" gear="1"/>
  </actuator>
</mujoco>
"""


class QuadrupedWalkEnv(OmnibrainBaseEnv):
    """Quadruped locomotion task. Target = forward distance. Bin 2."""

    def __init__(self, target_distance: float = 1.0, **kwargs):
        self.target_distance = target_distance
        super().__init__(max_episode_steps=500, **kwargs)

    def _build_scene(self):
        candidates = [
            Path.home() / "mujoco_menagerie" / "unitree_go1" / "go1.xml",
            Path("C:/mujoco_menagerie/unitree_go1/go1.xml"),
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
        return -abs(progress - 1.0)

    def _terminated(self):
        torso_x = float(self.data.xpos[1][0])
        return torso_x >= self.target_distance

    def _get_obs(self):
        prop = np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)
        return {
            "proprioception": prop,
            "torso_x": np.array([float(self.data.xpos[1][0])], dtype=np.float32),
        }


__all__ = ["QuadrupedWalkEnv"]