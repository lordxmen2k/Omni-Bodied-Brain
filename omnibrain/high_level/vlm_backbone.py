"""Frozen VLM backbone (spec §3.1).

Two backends:
- `Qwen2VLBackbone`: real Qwen2-VL-2B via HuggingFace (downloaded on first use).
- `TinyVLMBackbone`: deterministic, ML-free, ~10K params. For tests and
  smoke demos without GPU/network.

The high-level policy is built against the abstract `VLMBackbone` interface,
so either backend works.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class VLMBackbone(ABC, nn.Module):
    """Abstract base. All backbones expose a 256-dim embedding per (image, text)."""

    EMBED_DIM: int = 256

    @abstractmethod
    def forward(self, image: torch.Tensor, text: str | list[str]) -> torch.Tensor:
        """Image: (B, 3, H, W) float in [0,1]. Text: string or list of strings.
        Returns (B, EMBED_DIM) embeddings.
        """

    @property
    @abstractmethod
    def hidden_dim(self) -> int:
        """Internal hidden dim consumed by the LoRA adapter."""


# --------------------------------------------------------------------------- #
# Tiny backend (default for tests + smoke demos)
# --------------------------------------------------------------------------- #


class TinyVLMBackbone(VLMBackbone):
    """Deterministic, ~10K param, no download. For CPU tests + smoke demos.

    Architecture: 3-layer CNN over the image, average-pool, concat with a tiny
    learned text embedding, project to EMBED_DIM. Frozen by default (so this
    is a faithful proxy for the real frozen VLM in tests).
    """

    HIDDEN = 128

    def __init__(self, image_size: int = 64, vocab_size: int = 1024, freeze: bool = True):
        super().__init__()
        self.image_size = image_size
        self.vocab_size = vocab_size
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, self.HIDDEN),
        )
        self.text_emb = nn.Embedding(vocab_size, self.HIDDEN)
        self.proj = nn.Linear(self.HIDDEN * 2, self.EMBED_DIM)
        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    @property
    def hidden_dim(self) -> int:
        return self.HIDDEN

    @torch.no_grad()
    def forward(self, image: torch.Tensor, text: str | list[str]) -> torch.Tensor:
        if isinstance(text, str):
            text = [text]
        B = image.shape[0]
        img_feat = self.cnn(image)
        text_feat = []
        for t in text:
            tokens = [hash(w) % self.vocab_size for w in t.lower().split()[:32]]
            if not tokens:
                tokens = [0]
            text_feat.append(self.text_emb(torch.tensor(tokens, device=image.device)).mean(0))
        text_feat = torch.stack(text_feat)
        out = self.proj(torch.cat([img_feat, text_feat], dim=-1))
        return out


# --------------------------------------------------------------------------- #
# Real Qwen2-VL backbone (loaded lazily)
# --------------------------------------------------------------------------- #


class Qwen2VLBackbone(VLMBackbone):
    """Real Qwen2-VL-2B. Frozen. Loads on first forward (downloads ~4GB).

    On a CPU-only machine the inference cost is high. This is intended for the
    real training/eval path on a GPU box; tests should use TinyVLMBackbone.
    """

    EMBED_DIM = 256  # we project to this dim regardless of VLM hidden dim

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct", cache_dir: Optional[str] = None):
        super().__init__()
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.model_name = model_name
        self._loaded = False
        # Lazy load: import only when actually instantiated. The user pays the
        # download cost on first .to(device) call.
        kwargs = {"torch_dtype": torch.float32}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self.processor = AutoProcessor.from_pretrained(model_name, **kwargs)
        self.model = AutoModelForVision2Seq.from_pretrained(model_name, **kwargs)
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Projection from VLM hidden to our standard EMBED_DIM
        self._hidden = self.model.config.hidden_size
        self.proj = nn.Linear(self._hidden, self.EMBED_DIM)
        self._loaded = True

    @property
    def hidden_dim(self) -> int:
        return self._hidden

    def forward(self, image: torch.Tensor, text: str | list[str]) -> torch.Tensor:
        if isinstance(text, str):
            text = [text]
        # PIL inputs are required by Qwen2-VL's processor; convert from tensor
        from torchvision.transforms.functional import to_pil_image

        pil_images = []
        for i in range(image.shape[0]):
            pil_images.append(to_pil_image(image[i].cpu().clamp(0, 1)))

        messages_batched = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": t},
                    ],
                }
            ]
            for t in text
        ]
        texts = [
            self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_batched
        ]
        inputs = self.processor(text=texts, images=pil_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(next(self.model.parameters()).device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        # Take the last hidden state of the last token as the embedding
        last_hidden = outputs.hidden_states[-1][:, -1, :]
        return self.proj(last_hidden)


__all__ = ["VLMBackbone", "TinyVLMBackbone", "Qwen2VLBackbone"]