"""Composite high-level training loss (spec §3.1).

Five components per spec:
1. Cross-entropy on `primitive` (discrete)
2. MSE on continuous `params` (per-primitive head)
3. Cross-entropy on object class (when target_type=OBJECT_CLASS), or L1 on
   pixel coords (when target_type=PIXEL_COORDS)
4. BCE on `done_signal`
5. Auxiliary MSE on `sub_goal_embedding` (helps cross-body transfer)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from omnibrain.high_level.decoder_head import DecoderOutput


@dataclass
class CompositeLossWeights:
    """Tunable loss weights. Spec §3.1 doesn't dictate; these are defaults."""

    primitive: float = 1.0
    params: float = 0.5
    target_type: float = 0.5
    object_class: float = 0.5
    pixel_coords: float = 0.5
    done_signal: float = 0.3
    embedding: float = 0.1


def composite_loss(
    out: DecoderOutput,
    target_primitive_idx: torch.Tensor,         # (B,)
    target_target_type_idx: torch.Tensor,       # (B,)
    target_object_idx: torch.Tensor,            # (B,)
    target_pixel_coords: torch.Tensor,          # (B, 2)
    target_params: torch.Tensor,                # (B, PARAMS_DIM)
    target_done_signal: torch.Tensor,           # (B,) in [0,1]
    target_embedding: torch.Tensor,             # (B, in_dim) auxiliary
    weights: CompositeLossWeights | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute the composite loss.

    Returns (loss, components_dict). The dict has each component's value for
    logging.
    """
    w = weights or CompositeLossWeights()

    # 1. Primitive CE
    l_primitive = F.cross_entropy(out.primitive_logits, target_primitive_idx)

    # 2. Params MSE
    l_params = F.mse_loss(out.params, target_params)

    # 3a. Target type CE
    l_target_type = F.cross_entropy(out.target_logits, target_target_type_idx)
    # 3b. Object class CE (auxiliary — always computed, masked by target_type in future)
    l_object = F.cross_entropy(out.object_logits, target_object_idx)
    # 3c. Pixel coords L1
    l_pixel = F.l1_loss(out.pixel_coords, target_pixel_coords)

    # 4. Done signal BCE
    l_done = F.binary_cross_entropy_with_logits(out.done_logit, target_done_signal)

    # 5. Embedding auxiliary MSE
    l_embed = F.mse_loss(out.embedding, target_embedding)

    total = (
        w.primitive * l_primitive
        + w.params * l_params
        + w.target_type * l_target_type
        + w.object_class * l_object
        + w.pixel_coords * l_pixel
        + w.done_signal * l_done
        + w.embedding * l_embed
    )

    return total, {
        "loss": float(total.item()),
        "primitive": float(l_primitive.item()),
        "params": float(l_params.item()),
        "target_type": float(l_target_type.item()),
        "object_class": float(l_object.item()),
        "pixel_coords": float(l_pixel.item()),
        "done_signal": float(l_done.item()),
        "embedding": float(l_embed.item()),
    }


__all__ = ["CompositeLossWeights", "composite_loss"]