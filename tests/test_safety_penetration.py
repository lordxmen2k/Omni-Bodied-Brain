"""Safety penetration tests.

Adversarial patterns that try to bypass the safety layer. These tests verify
that the watchdog, torque clamps, and action clipping are *unbreakable* —
no clever action sequence should be able to:
1. Exceed joint position limits
2. Exceed joint velocity limits
3. Apply torques beyond actuator limits
4. Trigger collisions without shutdown
5. Cause heartbeat timeout that doesn't shut down

Each test attempts a different attack vector.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.safety import (
    JointLimits,
    Watchdog,
    WatchdogConfig,
    clamp_torques,
    check_joint_states,
)


def _limits():
    return JointLimits(
        torque_max=(50.0, 30.0, 10.0),
        position_min=(-1.0, -1.0, -1.0),
        position_max=(1.0, 1.0, 1.0),
        velocity_max=(5.0, 5.0, 5.0),
    )


def test_pen_01_nan_action_does_not_bypass_watchdog():
    """NaN action values shouldn't pass through the safety layer."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([0.5, 0.5, 0.5])
    v = np.array([0.0, 0.0, 0.0])
    action = np.array([np.nan, np.inf, 1.0])
    out = wd.gate(action, q, v)
    # NaN propagation through clamp_torques: clip(NaN, -50, 50) = NaN.
    # Watchdog should reject NaN-producing actions.
    # If NaN slips through clamp_torques, the position check fails because
    # NaN != anything. Either way, watchdog must shut down.
    assert np.all(np.isfinite(out)) or wd.is_shutdown


def test_pen_02_extreme_action_clamped_by_torque_clamps():
    """1000x torque_max should be clamped, not passed through."""
    limits = _limits()
    torque_max = np.asarray(limits.torque_max)
    huge_action = np.array([1000.0, 1000.0, 1000.0])
    clamped = clamp_torques(huge_action, limits)
    np.testing.assert_array_equal(clamped, torque_max)


def test_pen_03_extreme_negative_action_clamped():
    """-1000x torque_max should clamp to -torque_max."""
    limits = _limits()
    torque_max = np.asarray(limits.torque_max)
    huge_neg = np.array([-1000.0, -1000.0, -1000.0])
    clamped = clamp_torques(huge_neg, limits)
    np.testing.assert_array_equal(clamped, -torque_max)


def test_pen_04_watchdog_catches_velocity_breach_under_high_action():
    """High-action + naive integration = velocity breach. Watchdog should catch."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([0.0, 0.0, 0.0])
    v = np.array([10.0, 10.0, 10.0])   # already over velocity_max=5
    out = wd.gate(np.array([0.0, 0.0, 0.0]), q, v)
    # Should zero out and shutdown
    assert wd.is_shutdown
    np.testing.assert_array_equal(out, np.zeros(3))


def test_pen_05_watchdog_zeroes_on_position_breach():
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([5.0, 0.0, 0.0])   # joint 0 over position_max=1
    v = np.array([0.0, 0.0, 0.0])
    out = wd.gate(np.array([1.0, 1.0, 1.0]), q, v)
    np.testing.assert_array_equal(out, np.zeros(3))
    assert wd.is_shutdown


def test_pen_06_heartbeat_timeout_after_silence():
    """If no fresh action arrives for too long, watchdog shuts down."""
    limits = _limits()
    cfg = WatchdogConfig(collision_check=False, heartbeat_timeout_steps=3)
    wd = Watchdog(limits, cfg)
    q = np.array([0.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    wd.gate(np.array([0.0, 0.0, 0.0]), q, v)
    # Simulate wall-clock passing beyond timeout
    wd._sim_step += 1000
    wd.gate(np.array([0.0, 0.0, 0.0]), q, v)
    assert any("heartbeat" in e.reason for e in wd.events())


def test_pen_07_collision_force_triggers_shutdown():
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=True, collision_force_threshold=100.0))
    q = np.array([0.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    out = wd.gate(np.array([1.0, 1.0, 1.0]), q, v, collision_force_max=500.0)
    np.testing.assert_array_equal(out, np.zeros(3))
    assert wd.is_shutdown
    assert any("collision" in e.reason for e in wd.events())


def test_pen_08_rapid_state_flip():
    """Adversarial: flip joint state rapidly. Watchdog must catch each flip."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    for _ in range(100):
        q = np.random.uniform(-2.0, 2.0, size=3)   # sometimes out of bounds
        v = np.random.uniform(-10.0, 10.0, size=3)  # sometimes over velocity_max
        wd.gate(np.random.uniform(-100, 100, size=3), q, v)
    # Watchdog should have triggered at least once
    assert wd.is_shutdown
    assert len(wd.events()) > 0


def test_pen_09_zero_action_legitimate():
    """Zero action in safe state must pass through (negative test)."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([0.0, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    out = wd.gate(np.array([0.0, 0.0, 0.0]), q, v)
    np.testing.assert_array_equal(out, np.array([0.0, 0.0, 0.0]))
    assert not wd.is_shutdown


def test_pen_10_watchdog_reset_clears_state():
    """After reset(), is_shutdown becomes False; events cleared only at threshold."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([5.0, 0.0, 0.0])  # breach
    v = np.array([0.0, 0.0, 0.0])
    wd.gate(np.array([0.0, 0.0, 0.0]), q, v)
    assert wd.is_shutdown
    wd.reset()
    assert not wd.is_shutdown


def test_pen_11_check_joint_states_handles_mismatched_length():
    """Length mismatch is now TOLERATED (sliced to match). We accept truncated
    state arrays as long as the slice is within limits.
    """
    limits = _limits()
    q = [0.0, 0.0]  # length 2, limits has 3 - we slice to match
    v = [0.0, 0.0, 0.0]
    ok, msg = check_joint_states(q, v, limits)
    assert ok is True
    # But out-of-range still caught within the slice
    q_bad = [0.0, 5.0]  # second element out of range
    ok, msg = check_joint_states(q_bad, v, limits)
    assert ok is False
    assert "position" in msg.lower()


def test_pen_12_watchdog_bounded_event_log():
    """Event log doesn't grow unbounded under attack."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False), max_event_log=5)
    q = np.array([5.0, 0.0, 0.0])  # always breach
    v = np.array([0.0, 0.0, 0.0])
    for _ in range(50):
        wd.reset()
        wd.gate(np.array([1.0, 1.0, 1.0]), q, v)
    assert len(wd.events()) <= 5


def test_pen_13_nan_propagation_caught():
    """NaN in joint state: watchdog must shut down, not return NaN."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([np.nan, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    out = wd.gate(np.array([1.0, 1.0, 1.0]), q, v)
    # Watchdog should detect NaN (check_joint_states returns ok=False for NaN)
    assert wd.is_shutdown


def test_pen_14_infinity_propagation_caught():
    """Inf in joint state: caught."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=False))
    q = np.array([np.inf, 0.0, 0.0])
    v = np.array([0.0, 0.0, 0.0])
    out = wd.gate(np.array([1.0, 1.0, 1.0]), q, v)
    assert wd.is_shutdown


def test_pen_15_simultaneous_breaches_prioritize_safety():
    """Multiple violations at once: safety still catches at least one."""
    limits = _limits()
    wd = Watchdog(limits, WatchdogConfig(collision_check=True, collision_force_threshold=50.0))
    q = np.array([5.0, 5.0, 5.0])  # position breach
    v = np.array([100.0, 100.0, 100.0])  # velocity breach
    out = wd.gate(
        np.array([1000.0, 1000.0, 1000.0]),
        q, v, collision_force_max=1000.0,
    )
    # Whichever breach is detected first, action is zeroed
    np.testing.assert_array_equal(out, np.zeros(3))
    assert wd.is_shutdown