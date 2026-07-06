"""High-level policy stack (frozen VLM + LoRA + structured sub-goal decoder).

Module map (per spec §3.1):
- vlm_backbone.py      — Qwen2-VL wrapper (frozen); Phase 1 implementation
- lora_adapter.py      — LoRA layers; Phase 1
- sub_goal_decoder.py  — structured predicate (REAL, in this package)
- policy.py            — composed high_level_step(image, instruction) -> SubGoal
- losses.py            — composite training loss
"""

from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)

__all__ = ["Primitive", "SubGoal", "TargetType", "Termination"]
