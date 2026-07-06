"""Sub-goal termination logic (spec §3.1 / §3.2).

Precedence: safety_shutdown > done_signal > time_budget.

This is the single function every body type uses to decide when to hand back
control to the high-level policy. Keep this small and tested.
"""

from __future__ import annotations

from dataclasses import dataclass

from omnibrain.high_level.sub_goal_decoder import SubGoal


class TerminationReason:
    CONTINUE = "continue"
    ACHIEVED = "achieved"
    SAFETY = "safety"
    BUDGET = "budget"


@dataclass
class TerminationResult:
    terminated: bool
    reason: str  # one of TerminationReason
    elapsed_s: float


def is_terminated(
    sub_goal: SubGoal,
    elapsed_s: float,
    done_logit: float | None = None,
    safety_shutdown: bool = False,
) -> TerminationResult:
    """Decide whether the current sub-goal execution should stop.

    Parameters
    ----------
    sub_goal : SubGoal
        The active structured sub-goal.
    elapsed_s : float
        Wall-clock (or sim time) since the sub-goal became active.
    done_logit : float | None
        Raw logit from the low-level controller's completion classifier.
        If None, the done_signal leg of the precedence chain is skipped.
    safety_shutdown : bool
        True if the watchdog fired. Always wins.

    Returns
    -------
    TerminationResult
        `terminated=True` iff the sub-goal should hand back. `reason` is one of
        TerminationReason.ACHIEVED / SAFETY / BUDGET. CONTINUE is returned when
        `terminated=False`.
    """
    # 1. Safety always wins.
    if safety_shutdown:
        return TerminationResult(True, TerminationReason.SAFETY, elapsed_s)

    # 2. Learned completion classifier, if available.
    if done_logit is not None:
        import math  # local; tiny import to keep module importable without numpy

        threshold = sub_goal.termination.done_signal_threshold
        # Sigmoid -> probability. Done when p > threshold.
        p = 1.0 / (1.0 + math.exp(-done_logit))
        if p > threshold:
            return TerminationResult(True, TerminationReason.ACHIEVED, elapsed_s)

    # 3. Budget exhausted.
    if elapsed_s >= sub_goal.termination.time_budget_s:
        return TerminationResult(True, TerminationReason.BUDGET, elapsed_s)

    return TerminationResult(False, TerminationReason.CONTINUE, elapsed_s)


__all__ = ["TerminationReason", "TerminationResult", "is_terminated"]
