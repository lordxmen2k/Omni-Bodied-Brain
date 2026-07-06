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
    env = Cls(**kw)
    env.reset(seed=0)
    truncated = False
    steps = 0
    for _ in range(50):
        action = env.action_space.sample()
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


def test_quadruped_fallback_loads():
    env = QuadrupedWalkEnv()
    obs, _ = env.reset(seed=0)
    # 8 actuated joints in fallback
    assert env.action_space.shape == (8,)
    env.close()


def test_humanoid_fallback_loads():
    env = HumanoidWalkEnv()
    obs, _ = env.reset(seed=0)
    # 6 actuated joints in fallback (r/l hip, knee, ankle)
    assert env.action_space.shape == (6,)
    env.close()


def test_mobile_manipulator_fallback_loads():
    env = MobileManipulatorReachEnv()
    obs, _ = env.reset(seed=0)
    # 5 actuated joints in fallback (base_x, base_y, shoulder, elbow, wrist)
    assert env.action_space.shape == (5,)
    env.close()


def test_wheeled_fallback_loads():
    env = WheeledNavEnv()
    obs, _ = env.reset(seed=0)
    # 2 actuated joints in fallback
    assert env.action_space.shape == (2,)
    env.close()