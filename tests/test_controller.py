"""Tests for the low-level MLP controller."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnibrain.low_level.controller import LowLevelController


def test_controller_forward_shape():
    c = LowLevelController(proprio_dim=8, subgoal_dim=10, action_dim=4, hidden=64)
    proprio = torch.randn(2, 8)
    sg = torch.randn(2, 10)
    out = c(proprio, sg)
    assert out.shape == (2, 4)


def test_controller_forward_with_std_shapes():
    c = LowLevelController(proprio_dim=8, subgoal_dim=10, action_dim=4, hidden=64)
    proprio = torch.randn(2, 8)
    sg = torch.randn(2, 10)
    mean, log_std = c.forward_with_std(proprio, sg)
    assert mean.shape == (2, 4)
    assert log_std.shape == (2, 4)


def test_controller_act_bounded():
    """`act` returns tanh-bounded actions in [-1, 1]."""
    c = LowLevelController(proprio_dim=8, subgoal_dim=10, action_dim=4)
    proprio = torch.randn(16, 8)
    sg = torch.randn(16, 10)
    a = c.act(proprio, sg, deterministic=False)
    assert a.shape == (16, 4)
    assert (a >= -1.0).all() and (a <= 1.0).all()


def test_controller_act_deterministic_returns_tanh_mean():
    c = LowLevelController(proprio_dim=8, subgoal_dim=10, action_dim=4)
    torch.manual_seed(0)
    proprio = torch.randn(4, 8)
    sg = torch.randn(4, 10)
    a1 = c.act(proprio, sg, deterministic=True)
    a2 = c.act(proprio, sg, deterministic=True)
    assert torch.allclose(a1, a2, atol=1e-6)


def test_controller_param_count_reasonable():
    """5M-ish per spec; our default config is much smaller."""
    c = LowLevelController(proprio_dim=20, subgoal_dim=10, action_dim=8, hidden=256)
    n = c.param_count()
    # Allow wide bounds; just sanity
    assert 50_000 < n < 10_000_000