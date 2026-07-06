"""Tests for the structured sub-goal decoder head + helpers."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnibrain.high_level.decoder_head import (
    PARAMS_DIM,
    DecoderOutput,
    SubGoalDecoderHead,
    decode_sub_goal_from_logits,
    flatten_sub_goal,
)
from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)


def test_decoder_head_forward_shapes():
    head = SubGoalDecoderHead(in_dim=128, hidden_dim=64)
    x = torch.randn(2, 128)
    out = head(x)
    assert out.primitive_logits.shape == (2, len(Primitive))
    assert out.target_logits.shape == (2, len(TargetType))
    assert out.object_logits.shape == (2, 32)
    assert out.pixel_coords.shape == (2, 2)
    assert out.params.shape == (2, PARAMS_DIM)
    assert out.done_logit.shape == (2,)
    assert out.embedding.shape == (2, 128)


def test_decoder_pixel_coords_bounded():
    head = SubGoalDecoderHead()
    x = torch.randn(8, 256) * 5  # large input
    out = head(x)
    assert (out.pixel_coords >= -1.0).all() and (out.pixel_coords <= 1.0).all()


def test_decode_argmax_produces_valid_sub_goal():
    head = SubGoalDecoderHead()
    x = torch.randn(1, 256)
    out = head(x)
    sg = decode_sub_goal_from_logits(out, time_budget_s=3.0)
    assert isinstance(sg, SubGoal)
    assert sg.primitive in Primitive
    assert sg.target_type in TargetType
    assert sg.termination.time_budget_s == 3.0


def test_decode_with_forced_indices():
    head = SubGoalDecoderHead()
    x = torch.randn(1, 256)
    out = head(x)
    sg = decode_sub_goal_from_logits(
        out,
        target_class_index=5,
        primitive_index=list(Primitive).index(Primitive.GRASP),
        time_budget_s=2.0,
    )
    assert sg.primitive is Primitive.GRASP
    assert sg.target == "obj_5"
    assert sg.termination.time_budget_s == 2.0


def test_flatten_sub_goal_shape():
    sg = SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="red_cube",
        primitive=Primitive.GRASP,
        params={"p0": 0.5, "p1": 0.3, "p2": 0.1, "p3": 0.7},
        termination=Termination(time_budget_s=4.0),
    )
    v = flatten_sub_goal(sg)
    assert v.shape == (10,)
    assert v[0] == float(list(Primitive).index(Primitive.GRASP))


def test_flatten_sub_goal_pixel_target():
    sg = SubGoal(
        target_type=TargetType.PIXEL_COORDS,
        target=(0.5, -0.3),
        primitive=Primitive.REACH,
        params={},
    )
    v = flatten_sub_goal(sg)
    assert v[2] == 0.5
    assert v[3] == -0.3


def test_decoder_head_param_count():
    head = SubGoalDecoderHead()
    n = sum(p.numel() for p in head.parameters())
    # Rough sanity: between 50K and 500K for our config
    assert 50_000 < n < 1_000_000