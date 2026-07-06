"""Tests for VLM backbones (no real model download required)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnibrain.high_level.vlm_backbone import TinyVLMBackbone


def test_tiny_vlm_frozen_by_default():
    bb = TinyVLMBackbone()
    for p in bb.parameters():
        assert not p.requires_grad


def test_tiny_vlm_forward_shape():
    bb = TinyVLMBackbone(image_size=32)
    img = torch.rand(2, 3, 32, 32)
    out = bb(img, ["hello world", "goodbye world"])
    assert out.shape == (2, bb.EMBED_DIM)


def test_tiny_vlm_single_text_input():
    bb = TinyVLMBackbone(image_size=32)
    img = torch.rand(1, 3, 32, 32)
    out = bb(img, "single string")
    assert out.shape == (1, bb.EMBED_DIM)


def test_tiny_vlm_deterministic():
    """Same input -> same output (no random ops in forward)."""
    torch.manual_seed(0)
    bb = TinyVLMBackbone(image_size=16)
    img = torch.rand(1, 3, 16, 16)
    out1 = bb(img, "test")
    out2 = bb(img, "test")
    assert torch.allclose(out1, out2, atol=1e-6)


def test_tiny_vlm_hidden_dim():
    bb = TinyVLMBackbone()
    assert bb.hidden_dim == bb.HIDDEN
    assert bb.hidden_dim > 0