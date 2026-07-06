"""Tests for the Open X-Embodiment loader and synthetic relabeler."""

from __future__ import annotations

import pytest

from omnibrain.data.open_x_embodiment import (
    infer_primitive_from_text,
    infer_target_from_text,
    relabel_trajectory_step,
    synthetic_sub_goal_samples,
)


def test_infer_grasp_from_text():
    assert infer_primitive_from_text("pick up the red cube") is __import__(
        "omnibrain.high_level.sub_goal_decoder", fromlist=["Primitive"]
    ).Primitive.GRASP


def test_infer_push_from_text():
    from omnibrain.high_level.sub_goal_decoder import Primitive
    assert infer_primitive_from_text("push the button") is Primitive.PUSH


def test_infer_navigate_from_text():
    from omnibrain.high_level.sub_goal_decoder import Primitive
    assert infer_primitive_from_text("navigate to the kitchen") is Primitive.NAVIGATE


def test_infer_reach_from_text():
    from omnibrain.high_level.sub_goal_decoder import Primitive
    assert infer_primitive_from_text("reach the door") is Primitive.REACH


def test_infer_target_returns_object_class():
    from omnibrain.high_level.sub_goal_decoder import TargetType
    tt, target = infer_target_from_text("pick up the red cube")
    assert tt is TargetType.OBJECT_CLASS


def test_synthetic_yields_n_samples():
    samples = list(synthetic_sub_goal_samples(n=10, image_size=32))
    assert len(samples) == 10
    s = samples[0]
    assert s.image.shape == (3, 32, 32)
    assert isinstance(s.instruction, str)
    assert s.sub_goal is not None


def test_synthetic_deterministic_for_same_seed():
    a = list(synthetic_sub_goal_samples(n=5, seed=42))
    b = list(synthetic_sub_goal_samples(n=5, seed=42))
    for sa, sb in zip(a, b):
        assert (sa.image == sb.image).all()
        assert sa.instruction == sb.instruction


def test_relabel_returns_sub_goal():
    from omnibrain.high_level.sub_goal_decoder import SubGoal
    sg = relabel_trajectory_step(
        obs={},
        instruction="grasp the cup",
        step_in_episode=0,
        episode_length=10,
        gripper_state=0.0,
    )
    assert isinstance(sg, SubGoal)


def test_open_x_embodiment_constructor_rejects_bad_body():
    from omnibrain.data.open_x_embodiment import OpenXEmbodimentDataset
    with pytest.raises(ValueError):
        OpenXEmbodimentDataset(body="not_a_real_body")