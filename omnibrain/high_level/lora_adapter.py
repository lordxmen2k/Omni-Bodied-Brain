"""LoRA adapter layers wrapping the frozen VLM attention (spec §3.1).

We use PEFT's LoraConfig. The LoRA layers are added on top of the frozen
backbone's attention projections. Only the LoRA + decoder are trained.

For TinyVLMBackbone (no attention), we add a small LoRA-like residual adapter
on top of the embedding. This keeps the same logical interface.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from omnibrain.high_level.vlm_backbone import TinyVLMBackbone, VLMBackbone


class TinyLoRAAdapter(nn.Module):
    """LoRA-like residual adapter for TinyVLMBackbone.

    Adds a low-rank residual on top of the (frozen) backbone embedding. This
    is the same idea as LoRA but applied to the final embedding rather than
    attention matrices — appropriate for the tiny backbone which has no
    attention layers.
    """

    def __init__(self, embed_dim: int = 256, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.rank = rank
        self.alpha = alpha
        self.lora_A = nn.Linear(embed_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, embed_dim, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.lora_B(self.lora_A(x))


class PEFTLoRAAdapter(nn.Module):
    """Real PEFT LoraConfig wrapper for HF models. Use with Qwen2VLBackbone.

    Construct via `PEFTLoRAAdapter.from_backbone(backbone)`.
    """

    @classmethod
    def from_backbone(
        cls,
        backbone: VLMBackbone,
        rank: int = 16,
        alpha: float = 32.0,
        target_modules: Optional[list[str]] = None,
    ) -> "PEFTLoRAAdapter":
        from peft import LoraConfig, get_peft_model

        if target_modules is None:
            target_modules = ["q_proj", "v_proj"]  # sensible defaults for Qwen2-VL
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        # Wrap backbone.model (the HF model) with PEFT
        # The PEFT path requires the underlying HF model; tiny backbones raise.
        if not hasattr(backbone, "model") or not hasattr(backbone.model, "config"):
            raise TypeError(
                "PEFTLoRAAdapter requires a backbone with an HF model attribute "
                "(e.g. Qwen2VLBackbone). Use TinyLoRAAdapter for TinyVLMBackbone."
            )
        wrapped = get_peft_model(backbone.model, config)
        instance = cls.__new__(cls)
        super(PEFTLoRAAdapter, instance).__init__()
        instance.wrapped = wrapped
        instance.backbone = backbone
        return instance

    def forward(self, image: torch.Tensor, text: str | list[str]) -> torch.Tensor:
        # The HF-wrapped model handles the LoRA injection internally.
        # Reuse the backbone's forward to produce a hidden-state-aligned
        # embedding, then project through the backbone's proj layer.
        return self.backbone(image, text)


def build_lora(backbone: VLMBackbone, rank: int = 16, alpha: float = 32.0) -> nn.Module:
    """Factory: returns the appropriate LoRA implementation for a backbone."""
    if isinstance(backbone, TinyVLMBackbone):
        return TinyLoRAAdapter(embed_dim=backbone.EMBED_DIM, rank=rank, alpha=alpha)
    return PEFTLoRAAdapter.from_backbone(backbone, rank=rank, alpha=alpha)


__all__ = ["TinyLoRAAdapter", "PEFTLoRAAdapter", "build_lora"]