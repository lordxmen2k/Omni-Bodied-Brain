"""Full high-level policy composition (spec §3.1).

The single entry point used at both train and inference time. Backbone is
frozen; LoRA + decoder are trainable.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from omnibrain.high_level.decoder_head import (
    DecoderOutput,
    SubGoalDecoderHead,
    decode_sub_goal_from_logits,
)
from omnibrain.high_level.lora_adapter import (
    PEFTLoRAAdapter,
    TinyLoRAAdapter,
    build_lora,
)
from omnibrain.high_level.sub_goal_decoder import SubGoal
from omnibrain.high_level.vlm_backbone import TinyVLMBackbone, VLMBackbone


class HighLevelPolicy(nn.Module):
    """Composition: backbone (frozen) + LoRA (trainable) + decoder head (trainable).

    Forward returns a `DecoderOutput` (for training) and `predict()` returns a
    `SubGoal` (for inference).
    """

    def __init__(
        self,
        backbone: VLMBackbone,
        lora: nn.Module | None = None,
        decoder: SubGoalDecoderHead | None = None,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        decoder_hidden: int = 256,
    ):
        super().__init__()
        self.backbone = backbone
        self.lora = lora or build_lora(backbone, rank=lora_rank, alpha=lora_alpha)
        self.decoder = decoder or SubGoalDecoderHead(
            in_dim=backbone.EMBED_DIM, hidden_dim=decoder_hidden
        )

    # Freeze backbone explicitly (defensive — callers may have done this)
    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def trainable_parameters(self):
        """Yield only LoRA + decoder parameters (backbone is frozen)."""
        return [p for n, p in self.named_parameters() if p.requires_grad]

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def forward(self, image: torch.Tensor, text: Union[str, list[str]]) -> DecoderOutput:
        emb = self.backbone(image, text)               # (B, EMBED_DIM), no grad
        # If using PEFTLoRAAdapter, the LoRA path was already applied inside
        # the backbone.forward. For TinyLoRAAdapter, apply the residual here.
        if isinstance(self.lora, TinyLoRAAdapter):
            emb = self.lora(emb)
        return self.decoder(emb)

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        text: Union[str, list[str]],
        time_budget_s: float = 5.0,
    ) -> SubGoal:
        """Greedy-decode a single SubGoal from image+text."""
        out = self.forward(image, text)
        # Batch size 1; we just take [0]
        single = DecoderOutput(
            primitive_logits=out.primitive_logits[0:1],
            target_logits=out.target_logits[0:1],
            object_logits=out.object_logits[0:1],
            pixel_coords=out.pixel_coords[0:1],
            params=out.params[0:1],
            done_logit=out.done_logit[0:1],
            embedding=out.embedding[0:1],
        )
        return decode_sub_goal_from_logits(single, time_budget_s=time_budget_s)


def high_level_step(image, instruction, policy: HighLevelPolicy) -> SubGoal:
    """Free-function wrapper matching the spec §3.1 signature.

    `image` may be a numpy array (H, W, 3) in [0, 255] or already a tensor
    (3, H, W) in [0, 1]. We normalize either way.
    """
    if not isinstance(image, torch.Tensor):
        import numpy as np

        image = torch.from_numpy(np.asarray(image)).float()
        if image.ndim == 3 and image.shape[-1] == 3:
            image = image.permute(2, 0, 1)
        if image.max() > 1.5:
            image = image / 255.0
    if image.ndim == 3:
        image = image.unsqueeze(0)
    return policy.predict(image, instruction)


__all__ = ["HighLevelPolicy", "high_level_step"]