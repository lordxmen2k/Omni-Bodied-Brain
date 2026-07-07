"""Tests for all body envs. Each should load, reset, and step."""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.environments.humanoid_env import HumanoidWalkEnv
from omnibrain.environments.quadruped_env import QuadrupedWalkEnv
from omnibrain.environments.mobile_manipulator_env import MobileManipulatorReachEnv
from omnibrain.environments.wheeled_env import WheeledNavEnv


BODIES = [
    ("franka", FrankaReachEnv, {}),
    ("humanoid", HumanoidWalkEnv, {}),
    ("quadruped", QuadrupedWalkEnv, {}),
    ("mobile_manipulator", MobileManipulatorReachEnv, {}),
    ("wheeled", WheeledNavEnv, {}),
]


@pytest.mark.parametrize("name,Cls,kw", BODIES, ids=[b[0] for b in BODIES])
def test_env_loads_and_resets(name, Cls, kw):
    env = Cls(**kw)
    obs, info = env.reset(seed=0)
    assert "proprioception" in obs
    assert env.action_space.shape[0] > 0
    env.close()


@pytest.mark.parametrize("name,Cls,kw", BODIES, ids=[b[0] for b in BODIES])
def test_env_steps_within_max_episode(name, Cls, kw):
    """Random actions from the action space produce at least one valid step.

    For real Menagerie bodies (H1, Go1) with position actuators, random
    full-range actions can destabilize the sim. Use a small bounded action
    for those cases to keep the smoke test stable.
    """
    env = Cls(**kw)
    env.reset(seed=0)
    is_fallback = getattr(env, "_using_fallback", True)
    truncated = False
    steps = 0
    for _ in range(50):
        if is_fallback:
            action = env.action_space.sample()
        else:
            # Real Menagerie body: use small bounded actions to avoid NaN
            action = env.action_space.low + 0.05 * (env.action_space.high - env.action_space.low)
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
        if terminated or truncated:
            break
    assert steps > 0
    env.close()


def test_franka_reach_includes_ee_and_target():
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    obs, _ = env.reset(seed=0)
    assert "ee_xyz" in obs
    assert "target_xyz" in obs
    assert obs["target_xyz"].shape == (3,)
    env.close()


def test_quadruped_loads():
    """Quadruped should load either fallback (8 joints) or Menagerie Go1 (12 joints)."""
    env = QuadrupedWalkEnv()
    env.reset(seed=0)
    n = env.action_space.shape[0]
    assert n in (8, 12), f"unexpected action_space: {n}"
    env.close()


def test_humanoid_loads():
    """Humanoid should load either fallback (6 joints) or Menagerie H1 (19 joints)."""
    env = HumanoidWalkEnv()
    env.reset(seed=0)
    n = env.action_space.shape[0]
    assert n in (6, 19), f"unexpected action_space: {n}"
    env.close()


def test_mobile_manipulator_loads():
    env = MobileManipulatorReachEnv()
    env.reset(seed=0)
    # 5 fallback or varies if Menagerie Fetch is added later
    assert env.action_space.shape[0] > 0
    env.close()


def test_wheeled_loads():
    env = WheeledNavEnv()
    env.reset(seed=0)
    assert env.action_space.shape[0] > 0
    env.close()