"""Image / language preprocessing (stub).

Phase 1 implementation. Until then, transformers' AutoProcessor for Qwen2-VL
handles image normalization + tokenization.
"""


def preprocess_image(image):
    raise NotImplementedError("Phase 1; see spec §4.1")


def preprocess_instruction(text: str) -> str:
    """Light normalization: lowercase, strip, collapse whitespace."""
    return " ".join(text.lower().strip().split())


__all__ = ["preprocess_image", "preprocess_instruction"]
