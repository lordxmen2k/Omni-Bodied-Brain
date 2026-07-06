"""Training-time action clipping (spec §3.3, mechanism #2).

Wraps a Gymnasium action space so any policy action is clipped to safe ranges
*before it ever leaves the wrapper*. This shapes the learned policy to never
propose forbidden actions in the first place — independent of
torque_clamps.py (which is the runtime safety net).
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ActionClipWrapper(gym.ActionWrapper):
    """Clip every action into [low, high] using NumPy.

    Compatible with continuous Box action spaces only. Discrete spaces pass
    through.

    Note: we read `self.action_space` lazily inside `action()` so this works
    even when the underlying env builds its action_space inside reset().
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._cached_low: np.ndarray | None = None
        self._cached_high: np.ndarray | None = None

    def _refresh_cache(self) -> None:
        if isinstance(self.action_space, spaces.Box):
            self._cached_low = self.action_space.low.astype(np.float32)
            self._cached_high = self.action_space.high.astype(np.float32)
        else:
            self._cached_low = None
            self._cached_high = None

    def action(self, action: np.ndarray) -> np.ndarray:
        self._refresh_cache()
        if self._cached_low is None or self._cached_high is None:
            return action
        a = np.asarray(action, dtype=np.float32)
        return np.clip(a, self._cached_low, self._cached_high)


__all__ = ["ActionClipWrapper"]
