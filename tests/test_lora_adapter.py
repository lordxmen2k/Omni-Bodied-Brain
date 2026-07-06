"""Tests for LoRA adapters."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnibrain.high_level.lora_adapter import TinyLoRAAdapter, build_lora
from omnibrain.high_level.vlm_backbone import TinyVLMBackbone


def test_tiny_lora_residual_zero_init():
    """LoRA-B should be zero-initialized so the residual starts as identity."""
    lora = TinyLoRAAdapter(embed_dim=64, rank=8)
    x = torch.randn(2, 64)
    # B is zero, so output == input
    out = lora(x)
    assert torch.allclose(out, x, atol=1e-6)


def test_tiny_lora_after_train_step_changes_output():
    """After updating B, the residual shifts."""
    lora = TinyLoRAAdapter(embed_dim=32, rank=4)
    x = torch.randn(1, 32)
    pre = lora(x).clone()
    # Manually perturb B
    with torch.no_grad():
        lora.lora_B.weight.add_(torch.randn_like(lora.lora_B.weight) * 0.1)
    post = lora(x)
    assert not torch.allclose(pre, post)


def test_build_lora_picks_correct_variant():
    bb = TinyVLMBackbone()
    lora = build_lora(bb, rank=8, alpha=16.0)
    assert isinstance(lora, TinyLoRAAdapter)
    assert lora.rank == 8


def test_lora_param_count_smaller_than_full():
    bb = TinyVLMBackbone()
    lora = TinyLoRAAdapter(embed_dim=bb.EMBED_DIM, rank=8)
    n_lora = sum(p.numel() for p in lora.parameters())
    n_bb = sum(p.numel() for p in bb.parameters())
    assert n_lora < n_bb  # LoRA is much smaller than the full backbone