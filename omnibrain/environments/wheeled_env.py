"""Wheeled env (Bin 3). Phase 2 implementation.

Loads TurtleBot from Menagerie if available; falls back to a 2-wheel
differential-drive base.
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
    <geom type="plane" size="5 5 0.1" rgba=".9 .9 .9 1" pos="0 0 0"/>
    <body name="base" pos="0 0 0.1">
      <joint name="x" type="hinge" axis="0 1 0" limited="true" range="-3.14 3.14"/>
      <joint name="y" type="hinge" axis="1 0 0" limited="true" range="-3.14 3.14"/>
      <geom type="cylinder" size="0.15 0.05" rgba=".5 .5 .5 1"/>
      <geom type="sphere" pos="0.15 0 0" size="0.06" rgba=".7 .7 .7 1"/>
      <geom type="sphere" pos="-0.15 0 0" size="0.06" rgba=".7 .7 .7 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="x" ctrlrange="-10 10" gear="1"/>
    <motor joint="y" ctrlrange="-10 10" gear="1"/>
  </actuator>
</mujoco>
"""


class WheeledNavEnv(OmnibrainBaseEnv):
    """Differential-drive navigation task. Target = XY point. Bin 3."""

    def __init__(self, target_xyz=(1.0, 1.0, 0.0), success_tol_cm: float = 30.0, **kwargs):
        self.target_xyz = np.asarray(target_xyz, dtype=np.float64)
        self.success_tol_cm = success_tol_cm
        super().__init__(max_episode_steps=400, **kwargs)

    def _build_scene(self):
        candidates = [
            Path.home() / "mujoco_menagerie" / "turtlebot" / "turtlebot.xml",
            Path("C:/mujoco_menagerie/turtlebot/turtlebot.xml"),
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
        pos = self.data.xpos[1][:2]
        dist = float(np.linalg.norm(pos - self.target_xyz[:2]))
        return -dist + (1.0 if dist <= (self.success_tol_cm / 100.0) else 0.0)

    def _terminated(self):
        pos = self.data.xpos[1][:2]
        return navigate_success(
            tuple(pos),
            tuple(self.target_xyz[:2]),
            tol_cm=self.success_tol_cm,
        )

    def _get_obs(self):
        prop = np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)
        return {
            "proprioception": prop,
            "base_xy": self.data.xpos[1][:2].astype(np.float32),
            "target_xy": self.target_xyz[:2].astype(np.float32),
        }


__all__ = ["WheeledNavEnv"]