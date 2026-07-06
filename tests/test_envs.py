"""Tests for env construction and reset/step loop.

Skips automatically if MuJoCo isn't installed.
"""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")
gymnasium = pytest.importorskip("gymnasium")


@pytest.fixture
def env_module():
    from omnibrain.environments import FrankaReachEnv, make_xml_env
    return FrankaReachEnv, make_xml_env


def test_empty_env_loads_and_steps(env_module):
    FrankaReachEnv, make_xml_env = env_module
    # Sanity: empty XML env loads
    env = make_xml_env()
    obs, info = env.reset(seed=0)
    assert "proprioception" in obs
    env.close()


def test_franka_reach_full_loop(env_module):
    FrankaReachEnv, _ = env_module
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    obs, info = env.reset(seed=0)
    assert "proprioception" in obs
    assert "ee_xyz" in obs
    assert "target_xyz" in obs
    total_reward = 0.0
    steps = 0
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break
    assert steps > 0
    assert isinstance(total_reward, float)
    env.close()


def test_franka_reach_env_loads(env_module):
    FrankaReachEnv, _ = env_module
    env = FrankaReachEnv()
    obs, info = env.reset(seed=0)
    assert "proprioception" in obs
    assert "ee_xyz" in obs
    assert "target_xyz" in obs
    # Action space dimensionality must match the model's nu
    n = env.model.nu
    assert env.action_space.shape == (n,)
    env.close()


def test_franka_reach_step_returns_valid_shapes(env_module):
    FrankaReachEnv, _ = env_module
    env = FrankaReachEnv(target_xyz=(0.5, 0.0, 0.3))
    env.reset(seed=0)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs["proprioception"].shape[0] > 0
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    env.close()


def test_franka_reach_respects_max_episode_steps(env_module):
    FrankaReachEnv, _ = env_module
    env = FrankaReachEnv() if False else FrankaReachEnv()
    # Bypass the demo's hard-coded MAX_EPISODE_STEPS=200 by reaching into the
    # private attribute; the truncation logic compares this on every step.
    env._max_episode_steps = 5
    env.reset(seed=0)
    truncated_seen = False
    for _ in range(20):
        action = env.action_space.sample()
        _, _, terminated, truncated, _ = env.step(action)
        if truncated:
            truncated_seen = True
            break
        if terminated:
            break
    assert truncated_seen is True
    env.close()
