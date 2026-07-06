"""Full high-level policy composition (spec §3.1).

The single entry point used at both train and inference time.
Phase 1 implementation: real composition. Stub for now.
"""

from __future__ import annotations

from omnibrain.high_level.sub_goal_decoder import SubGoal


def high_level_step(image, instruction, vlm, lora, decoder) -> SubGoal:
    """Compose frozen VLM + trainable LoRA + structured-predicate decoder.

    Returns the structured sub-goal. See omnibrain.high_level.sub_goal_decoder
    for the predicate shape.
    """
    raise NotImplementedError("Phase 1; see spec §3.1")
