"""Base Gymnasium env wrapping MuJoCo.

Body-specific envs (FrankaReachEnv, etc.) inherit from this and override
`_build_scene`, `_reward`, `_terminated`, etc.

This is the Python v1 version. The Rust deployment loop calls MuJoCo via the
C API directly (ADR-001).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from omnibrain.safety.action_clipping import ActionClipWrapper


DEFAULT_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 1"/>
    <geom type="plane" size="1 1 0.1" rgba=".9 .9 .9 1"/>
  </worldbody>
</mujoco>
"""


class OmnibrainBaseEnv(gym.Env):
    """Common base for all body envs.

    Subclasses must set `self.model` and `self.data` (MuJoCo MjModel/MjData)
    before calling `super()._setup_spaces()`. We keep it that way so subclasses
    can swap in their own URDF/MJCF and joint layout.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 200}

    def __init__(
        self,
        frame_skip: int = 5,
        max_episode_steps: int = 200,
        action_clip: bool = True,
    ):
        self.frame_skip = frame_skip
        self._max_episode_steps = max_episode_steps
        self._step_count = 0
        self._action_clip = action_clip

        # Subclass sets these
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self._renderer = None

    # --- To be overridden by subclasses ---
    def _build_scene(self) -> None:
        raise NotImplementedError

    def _reward(self, action: np.ndarray) -> float:
        raise NotImplementedError

    def _terminated(self) -> bool:
        return False

    def _get_obs(self) -> dict[str, np.ndarray]:
        return {
            "proprioception": np.concatenate(
                [self.data.qpos, self.data.qvel]
            ).astype(np.float32),
        }

    def _get_info(self) -> dict[str, Any]:
        return {}

    # --- Common Gymnasium API ---
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self._build_scene()
        if self.model is None or self.data is None:
            raise RuntimeError("subclass did not initialise model/data")
        # Some Menagerie bodies have initial qpos=0 which violates joint limits.
        # Subclasses can opt into safe init via _init_to_safe_state().
        if hasattr(self, "_init_to_safe_state"):
            self._init_to_safe_state()
        self._step_count = 0
        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        if self._action_clip and self.action_space is not None and isinstance(self.action_space, spaces.Box):
            action = np.clip(action, self.action_space.low, self.action_space.high)

        nctrl = self.model.nu if self.model is not None else action.shape[0]
        if action.shape[0] != nctrl:
            raise ValueError(f"action dim {action.shape[0]} != model nu {nctrl}")

        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        # Kinematic safeguard: if this env has been flagged as kinematic fallback,
        # override qpos directly to the action target. This guarantees clean
        # convergence to the target without integrator overshoot.
        if getattr(self, "_kinematic_override", False):
            self.data.qpos[:] = np.clip(action[: self.model.nq], self.model.jnt_range[:, 0], self.model.jnt_range[:, 1])
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()
        reward = float(self._reward(action))
        terminated = bool(self._terminated())
        truncated = self._step_count >= self._max_episode_steps
        info = self._get_info()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=240, width=320)
        self._renderer.update_scene(self.data)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def make_xml_env(xml_string: str = DEFAULT_XML, **kwargs) -> OmnibrainBaseEnv:
    """Factory for an empty scene (for unit tests + demos without a robot)."""
    env = _XMLStringEnv(xml_string, **kwargs)
    if env._action_clip:
        env = ActionClipWrapper(env)
    return env


class _XMLStringEnv(OmnibrainBaseEnv):
    def __init__(self, xml_string: str, **kwargs):
        super().__init__(**kwargs)
        self._xml_string = xml_string

    def _build_scene(self):
        self.model = mujoco.MjModel.from_xml_string(self._xml_string)
        self.data = mujoco.MjData(self.model)
        n_actuators = int(self.model.nu)
        # Empty env has 0 actuators; map that to an empty Box so Gymnasium's
        # action_space property has something to expose.
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(max(n_actuators, 1),),
            dtype=np.float32,
        )

    def _reward(self, action):
        return 0.0


__all__ = ["OmnibrainBaseEnv", "make_xml_env", "DEFAULT_XML"]
