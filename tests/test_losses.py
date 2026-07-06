"""Tests for the composite high-level training loss."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from omnibrain.high_level.decoder_head import PARAMS_DIM, DecoderOutput, SubGoalDecoderHead
from omnibrain.high_level.losses import CompositeLossWeights, composite_loss


def _make_outputs_and_targets(batch=4):
    head = SubGoalDecoderHead()
    x = torch.randn(batch, 256)
    out = head(x)
    targets = {
        "primitive_idx": torch.randint(0, 5, (batch,)),
        "target_type_idx": torch.randint(0, 2, (batch,)),
        "object_idx": torch.randint(0, 32, (batch,)),
        "pixel_coords": torch.randn(batch, 2),
        "params": torch.randn(batch, PARAMS_DIM),
        "done_signal": torch.randint(0, 2, (batch,)).float(),
        "embedding": torch.randn(batch, 256),
    }
    return out, targets


def test_loss_returns_total_and_components():
    out, t = _make_outputs_and_targets()
    loss, comps = composite_loss(
        out,
        target_primitive_idx=t["primitive_idx"],
        target_target_type_idx=t["target_type_idx"],
        target_object_idx=t["object_idx"],
        target_pixel_coords=t["pixel_coords"],
        target_params=t["params"],
        target_done_signal=t["done_signal"],
        target_embedding=t["embedding"],
    )
    assert loss.requires_grad is True
    assert "loss" in comps
    for k in ("primitive", "params", "target_type", "object_class", "pixel_coords", "done_signal", "embedding"):
        assert k in comps
        assert isinstance(comps[k], float)


def test_loss_decreases_when_decoder_fits_targets():
    """Toy check: a fresh decoder trained for a few steps lowers loss."""
    head = SubGoalDecoderHead()
    optim = torch.optim.Adam(head.parameters(), lr=1e-3)
    initial_loss = None
    for step in range(20):
        x = torch.randn(4, 256)
        out = head(x)
        _, comp = composite_loss(
            out,
            target_primitive_idx=torch.zeros(4, dtype=torch.long),
            target_target_type_idx=torch.zeros(4, dtype=torch.long),
            target_object_idx=torch.zeros(4, dtype=torch.long),
            target_pixel_coords=torch.zeros(4, 2),
            target_params=torch.zeros(4, PARAMS_DIM),
            target_done_signal=torch.zeros(4),
            target_embedding=torch.zeros(4, 256),
        )
        if initial_loss is None:
            initial_loss = comp["loss"]
        loss = composite_loss(
            out,
            target_primitive_idx=torch.zeros(4, dtype=torch.long),
            target_target_type_idx=torch.zeros(4, dtype=torch.long),
            target_object_idx=torch.zeros(4, dtype=torch.long),
            target_pixel_coords=torch.zeros(4, 2),
            target_params=torch.zeros(4, PARAMS_DIM),
            target_done_signal=torch.zeros(4),
            target_embedding=torch.zeros(4, 256),
        )[0]
        optim.zero_grad()
        loss.backward()
        optim.step()
    final = composite_loss(
        head(torch.randn(4, 256)),
        target_primitive_idx=torch.zeros(4, dtype=torch.long),
        target_target_type_idx=torch.zeros(4, dtype=torch.long),
        target_object_idx=torch.zeros(4, dtype=torch.long),
        target_pixel_coords=torch.zeros(4, 2),
        target_params=torch.zeros(4, PARAMS_DIM),
        target_done_signal=torch.zeros(4),
        target_embedding=torch.zeros(4, 256),
    )[1]["loss"]
    assert final < initial_loss


def test_loss_weights_change_relative_contribution():
    out, t = _make_outputs_and_targets()
    w_low = CompositeLossWeights(primitive=0.1, params=0.1)
    w_high = CompositeLossWeights(primitive=10.0, params=10.0)

    def _call(out, weights):
        return composite_loss(
            out,
            target_primitive_idx=t["primitive_idx"],
            target_target_type_idx=t["target_type_idx"],
            target_object_idx=t["object_idx"],
            target_pixel_coords=t["pixel_coords"],
            target_params=t["params"],
            target_done_signal=t["done_signal"],
            target_embedding=t["embedding"],
            weights=weights,
        )

    loss_low, _ = _call(out, w_low)
    loss_high, _ = _call(out, w_high)
    assert loss_high.item() > loss_low.item()