"""Tests for sub-goal termination logic.

These verify the precedence-ordered decision in
omnibrain.low_level.terminator.is_terminated. Per spec §3.1: safety >
done_signal > time_budget.
"""

from __future__ import annotations

import math

import pytest

from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)
from omnibrain.low_level.terminator import (
    TerminationReason,
    is_terminated,
)


def _sub_goal(budget: float = 5.0) -> SubGoal:
    return SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="x",
        primitive=Primitive.REACH,
        termination=Termination(time_budget_s=budget),
    )


def test_safety_wins_over_everything():
    sg = _sub_goal(budget=5.0)
    r = is_terminated(sg, elapsed_s=1.0, done_logit=10.0, safety_shutdown=True)
    assert r.terminated is True
    assert r.reason == TerminationReason.SAFETY


def test_done_signal_terminates_within_budget():
    sg = _sub_goal(budget=5.0)
    # logit=2 -> sigmoid ~0.88, above default threshold 0.5
    r = is_terminated(sg, elapsed_s=1.0, done_logit=2.0, safety_shutdown=False)
    assert r.terminated is True
    assert r.reason == TerminationReason.ACHIEVED


def test_budget_exhaustion_after_done_miss():
    sg = _sub_goal(budget=2.0)
    # done_logit very negative -> low probability
    r = is_terminated(sg, elapsed_s=3.0, done_logit=-10.0, safety_shutdown=False)
    assert r.terminated is True
    assert r.reason == TerminationReason.BUDGET


def test_continue_when_under_threshold_and_under_budget():
    sg = _sub_goal(budget=5.0)
    r = is_terminated(sg, elapsed_s=1.0, done_logit=-10.0, safety_shutdown=False)
    assert r.terminated is False
    assert r.reason == TerminationReason.CONTINUE


def test_continue_when_no_done_signal_provided():
    sg = _sub_goal(budget=5.0)
    r = is_terminated(sg, elapsed_s=1.0, done_logit=None, safety_shutdown=False)
    assert r.terminated is False


def test_threshold_can_be_tuned():
    sg = SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="x",
        primitive=Primitive.REACH,
        termination=Termination(time_budget_s=10.0, done_signal_threshold=0.95),
    )
    # logit=2 -> p~0.88, BELOW the higher threshold
    r = is_terminated(sg, elapsed_s=1.0, done_logit=2.0, safety_shutdown=False)
    assert r.terminated is False
