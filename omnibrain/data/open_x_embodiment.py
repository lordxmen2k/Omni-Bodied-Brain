"""Open X-Embodiment dataset loader + relabeling (spec §4.1, §6.4).

Phase 1 implementation. Stubbed now — full implementation lives in Month 1.
"""

from __future__ import annotations

from typing import Iterator


class OpenXEmbodimentDataset:
    """Lazy loader for Open X-Embodiment trajectories.

    Full impl (Month 1):
        - Filter to bodies in our v1 set (Franka, Sawyer, etc.)
        - Filter to primitives in our spec (reach, grasp, push, navigate)
        - Offline relabel trajectories -> structured SubGoal predicates
        - Yield (image, instruction, sub_goal) tuples

    Today: a transparent placeholder so other code can import without crashing.
    """

    def __init__(self, root: str | None = None, body_filter: list[str] | None = None):
        self.root = root
        self.body_filter = body_filter or []

    def __iter__(self) -> Iterator[dict]:
        raise NotImplementedError(
            "OpenXEmbodimentDataset relabeler is gated on Phase 1 (Month 1). "
            "See spec §6.4 for the relabeling rules."
        )


__all__ = ["OpenXEmbodimentDataset"]
