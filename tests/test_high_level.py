"""Tests for the structured sub-goal predicate (no ML deps required).

These verify the shape contract that the high-level decoder outputs and the
low-level consumes. If these break, nothing downstream will work.
"""

from __future__ import annotations

import pytest

from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)


def test_sub_goal_basic_construction():
    g = SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="red_cube",
        primitive=Primitive.GRASP,
        params={"approach_height_m": 0.3},
        termination=Termination(time_budget_s=4.0),
    )
    assert g.target == "red_cube"
    assert g.primitive is Primitive.GRASP
    assert g.params["approach_height_m"] == 0.3
    assert g.termination.time_budget_s == 4.0


def test_sub_goal_default_termination():
    g = SubGoal(
        target_type=TargetType.PIXEL_COORDS,
        target=(123, 456),
        primitive=Primitive.REACH,
    )
    # Default Termination has time_budget=5.0
    assert g.termination.time_budget_s == 5.0
    assert g.termination.done_signal_threshold == 0.5


def test_sub_goal_round_trip_dict():
    g = SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="blue_box",
        primitive=Primitive.PUSH,
        params={"direction_deg": 30.0, "distance_m": 0.2},
        termination=Termination(time_budget_s=2.5, done_signal_threshold=0.7),
    )
    d = g.to_dict()
    g2 = SubGoal.from_dict(d)
    assert g2.target == g.target
    assert g2.primitive == g.primitive
    assert dict(g2.params) == dict(g.params)
    assert g2.termination.time_budget_s == g.termination.time_budget_s


def test_sub_goal_frozen_immutable():
    """Frozen dataclass -> fields cannot be reassigned after construction.

    This is the property that matters for our pipeline: sub-goals flow through
    layers and we want contract-style guarantees they don't get mutated in
    transit.
    """
    from dataclasses import FrozenInstanceError

    g = SubGoal(
        target_type=TargetType.OBJECT_CLASS,
        target="red_cube",
        primitive=Primitive.REACH,
    )
    with pytest.raises(FrozenInstanceError):
        g.target = "blue_cube"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        g.primitive = Primitive.PUSH  # type: ignore[misc]


def test_primitive_enum_values():
    """The enum values are part of the on-wire format. Don't change casually."""
    assert {p.value for p in Primitive} == {"reach", "grasp", "push", "navigate", "stop"}


def test_target_type_enum_values():
    assert {t.value for t in TargetType} == {"object_class", "pixel_coords"}
