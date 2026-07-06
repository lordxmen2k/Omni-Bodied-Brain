"""Structured sub-goal predicate — the interface contract between high-level
and low-level policies (spec §3.1).

The shape is body-agnostic by construction: every body type consumes the same
predicate format. Concrete interpretation is the low-level policy's problem.

Locked in ADR-001 v0.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class Primitive(str, Enum):
    """Discrete primitive actions. Add more here; keep enum small for v1."""

    REACH = "reach"
    GRASP = "grasp"
    PUSH = "push"
    NAVIGATE = "navigate"
    STOP = "stop"


class TargetType(str, Enum):
    """How the high-level refers to what to act on."""

    OBJECT_CLASS = "object_class"   # symbolic, e.g. "red_cube"
    PIXEL_COORDS = "pixel_coords"   # visual grounding, e.g. (u, v) in image


@dataclass(frozen=True)
class Termination:
    """How the low-level policy knows when the sub-goal is done.

    Precedence is fixed: safety > done_signal > time_budget.
    Implemented in omnibrain.low_level.terminator.
    """

    time_budget_s: float = 5.0
    done_signal_threshold: float = 0.5  # sigmoid(logit) > threshold -> done


@dataclass(frozen=True)
class SubGoal:
    """A structured sub-goal predicate.

    This is the single source of truth for "what does a sub-goal look like"
    across all bodies. See omnibrain_spec_v2.md §3.1.
    """

    target_type: TargetType
    target: Any                           # str (class token) or (u, v) tuple
    primitive: Primitive
    params: Mapping[str, float] = field(default_factory=dict)
    termination: Termination = field(default_factory=Termination)

    def to_dict(self) -> dict:
        return {
            "target_type": self.target_type.value,
            "target": self.target,
            "primitive": self.primitive.value,
            "params": dict(self.params),
            "termination": {
                "time_budget_s": self.termination.time_budget_s,
                "done_signal_threshold": self.termination.done_signal_threshold,
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SubGoal":
        t = d["termination"]
        return cls(
            target_type=TargetType(d["target_type"]),
            target=d["target"],
            primitive=Primitive(d["primitive"]),
            params=dict(d.get("params", {})),
            termination=Termination(
                time_budget_s=t["time_budget_s"],
                done_signal_threshold=t["done_signal_threshold"],
            ),
        )


__all__ = ["Primitive", "TargetType", "Termination", "SubGoal", "SubGoalDecoderHead", "decode_sub_goal_from_logits", "flatten_sub_goal", "sub_goal_to_tensor", "PARAMS_DIM"]
