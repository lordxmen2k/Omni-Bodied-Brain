"""Tests for the cross-embodiment evaluation harness."""

from __future__ import annotations

import pytest

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.evaluation.cross_embodiment import (
    BodyBin,
    CrossEmbodimentEvaluator,
    build_body_to_env,
    evaluate_binned_transfer,
    load_body_bins,
)
from omnibrain.low_level.controller import LowLevelController
from omnibrain.safety import JointLimits, Watchdog, WatchdogConfig


def test_load_body_bins():
    bins = load_body_bins()
    assert "franka" in bins
    assert bins["franka"] == 1


def test_build_body_to_env_has_all_5_bodies():
    m = build_body_to_env()
    assert set(m.keys()) == {"franka", "humanoid", "quadruped", "mobile_manipulator", "wheeled"}


def test_cross_embodiment_evaluator_runs_episode():
    env = FrankaReachEnv()
    env.reset(seed=0)  # populates env.model
    proprio_dim = env.model.nq + env.model.nv
    subgoal_dim = 10
    action_dim = env.action_space.shape[0]
    controller = LowLevelController(proprio_dim, subgoal_dim, action_dim)
    limits = JointLimits(
        torque_max=tuple([50.0] * action_dim),
        position_min=tuple([-3.14] * env.model.nq),
        position_max=tuple([ 3.14] * env.model.nq),
        velocity_max=tuple([10.0] * env.model.nv),
    )
    watchdog = Watchdog(limits, WatchdogConfig(collision_check=False))
    ev = CrossEmbodimentEvaluator(n_episodes=1, max_subgoal_time_s=2.0)
    metrics = ev.run_episode(env, None, controller, watchdog)
    assert metrics.steps > 0
    assert metrics.elapsed_s > 0
    env.close()


def test_evaluate_binned_transfer_default_random_controller():
    result = evaluate_binned_transfer(
        training_bodies=["franka", "humanoid"],
        held_out_body="franka",
        n_episodes=1,
    )
    assert result.held_out_body == "franka"
    assert result.held_out_bin == 1
    assert isinstance(result.metrics.steps, int)


def test_evaluate_binned_transfer_rejects_unknown_body():
    with pytest.raises(KeyError):
        evaluate_binned_transfer(
            training_bodies=["franka"],
            held_out_body="nonexistent_body",
            n_episodes=1,
        )