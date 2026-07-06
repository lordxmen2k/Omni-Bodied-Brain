"""Sub-goal decoder head — turns a 256-dim embedding into a structured predicate.

Spec §3.1: composite output with discrete (primitive, target) + continuous
(params, done_signal). Loss components per spec:
- cross-entropy on `primitive`
- MSE on continuous `params` (per-primitive head)
- cross-entropy on object class (or L1 on pixel coords)
- BCE on `done_signal`
- auxiliary MSE on `sub_goal_embedding`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)


PARAMS_DIM = 4  # max number of continuous params per primitive


@dataclass
class DecoderOutput:
    """Loose output container; consumed by `decode_sub_goal_from_logits`."""

    primitive_logits: torch.Tensor   # (B, n_primitives)
    target_logits: torch.Tensor       # (B, n_target_types)
    object_logits: torch.Tensor       # (B, n_object_classes) for OBJECT_CLASS target
    pixel_coords: torch.Tensor        # (B, 2) for PIXEL_COORDS target
    params: torch.Tensor              # (B, PARAMS_DIM)
    done_logit: torch.Tensor          # (B,) raw logit
    embedding: torch.Tensor           # (B, embed_dim) auxiliary regression target


class SubGoalDecoderHead(nn.Module):
    """3-layer MLP → split heads for primitive, target, params, done, embedding.

    Single hidden trunk, multiple heads. Loss components are computed by
    `omnibrain.high_level.losses.composite_loss`.
    """

    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 256,
        n_primitives: int = len(Primitive),
        n_target_types: int = len(TargetType),
        n_object_classes: int = 32,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_primitives = n_primitives
        self.n_target_types = n_target_types
        self.n_object_classes = n_object_classes

        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Heads
        self.primitive_head = nn.Linear(hidden_dim, n_primitives)
        self.target_head = nn.Linear(hidden_dim, n_target_types)
        self.object_head = nn.Linear(hidden_dim, n_object_classes)
        self.pixel_head = nn.Linear(hidden_dim, 2)
        self.params_head = nn.Linear(hidden_dim, PARAMS_DIM)
        self.done_head = nn.Linear(hidden_dim, 1)
        self.embed_head = nn.Linear(hidden_dim, in_dim)  # auxiliary regression

    def forward(self, x: torch.Tensor) -> DecoderOutput:
        h = self.trunk(x)
        return DecoderOutput(
            primitive_logits=self.primitive_head(h),
            target_logits=self.target_head(h),
            object_logits=self.object_head(h),
            pixel_coords=torch.tanh(self.pixel_head(h)),  # bounded to [-1,1] (image coords)
            params=self.params_head(h),
            done_logit=self.done_head(h).squeeze(-1),
            embedding=self.embed_head(h),
        )


def decode_sub_goal_from_logits(
    out: DecoderOutput,
    target_class_index: Optional[int] = None,
    pixel: Optional[tuple[float, float]] = None,
    primitive_index: Optional[int] = None,
    time_budget_s: float = 5.0,
) -> SubGoal:
    """Greedy decode from logits to a structured SubGoal.

    Used at inference. If `primitive_index` and friends are not provided, the
    function takes the argmax over each head. For training, loss components
    are computed directly from `out` and we never call this function.
    """
    if primitive_index is None:
        primitive_index = int(out.primitive_logits.argmax(dim=-1).item())
    primitive = list(Primitive)[primitive_index]

    if target_class_index is not None:
        target_type = TargetType.OBJECT_CLASS
        target = f"obj_{target_class_index}"
    elif pixel is not None:
        target_type = TargetType.PIXEL_COORDS
        target = pixel
    else:
        tt_idx = int(out.target_logits.argmax(dim=-1).item())
        target_type = list(TargetType)[tt_idx]
        if target_type == TargetType.OBJECT_CLASS:
            obj_idx = int(out.object_logits.argmax(dim=-1).item())
            target = f"obj_{obj_idx}"
        else:
            px = float(out.pixel_coords[0, 0].item())
            py = float(out.pixel_coords[0, 1].item())
            target = (px, py)

    params_tensor = out.params.detach()
    params = {
        "p0": float(params_tensor[0, 0].item()),
        "p1": float(params_tensor[0, 1].item()),
        "p2": float(params_tensor[0, 2].item()),
        "p3": float(params_tensor[0, 3].item()),
    }

    termination = Termination(time_budget_s=time_budget_s)

    return SubGoal(
        target_type=target_type,
        target=target,
        primitive=primitive,
        params=params,
        termination=termination,
    )


def flatten_sub_goal(sub_goal: SubGoal) -> torch.Tensor:
    """Flatten a SubGoal to a fixed-size vector for low-level consumption.

    Layout:
      [0]  primitive index (one-hot -> index)
      [1]  target_type index
      [2]  target dim 0 (object class index, or pixel u)
      [3]  target dim 1 (pixel v, or 0)
      [4-7] params p0..p3
      [8]  time_budget_s / 10 (normalised)
      [9]  done_signal_threshold

    Output shape: (10,)
    """
    vec = torch.zeros(10, dtype=torch.float32)
    vec[0] = float(list(Primitive).index(sub_goal.primitive))
    vec[1] = float(list(TargetType).index(sub_goal.target_type))
    if isinstance(sub_goal.target, tuple):
        vec[2] = float(sub_goal.target[0])
        vec[3] = float(sub_goal.target[1])
    else:
        vec[2] = float(hash(str(sub_goal.target)) % 1000) / 1000.0
        vec[3] = 0.0
    keys = ["p0", "p1", "p2", "p3"]
    for i, k in enumerate(keys):
        vec[4 + i] = float(sub_goal.params.get(k, 0.0))
    vec[8] = float(sub_goal.termination.time_budget_s) / 10.0
    vec[9] = float(sub_goal.termination.done_signal_threshold)
    return vec


def sub_goal_to_tensor(sub_goal: SubGoal) -> torch.Tensor:
    """Alias for `flatten_sub_goal`. Stable name for downstream imports."""
    return flatten_sub_goal(sub_goal)


__all__ = [
    "PARAMS_DIM",
    "DecoderOutput",
    "SubGoalDecoderHead",
    "decode_sub_goal_from_logits",
    "flatten_sub_goal",
    "sub_goal_to_tensor",
]