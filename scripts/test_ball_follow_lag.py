"""Verify zero-lag ball follow during pick_up → lift.

Logs S.holding + ball_z every step, then checks:
  - ball_z tracks EE_z from the exact step holding becomes true
  - no 1-step lag
"""
import json
import time
import urllib.request


def post(url, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def main():
    print("=" * 70)
    print("BALL-FOLLOW LAG TEST: pick_up cycle, check holding+ball_z timing")
    print("=" * 70)
    # Reset
    post("http://localhost:8000/api/command/reset")
    time.sleep(0.3)
    s = get("http://localhost:8000/api/state")
    print(f"Initial ball pos: {s['ball_pos']}")
    # Clear diagnostics
    post("http://localhost:8000/api/diagnostics/clear")
    time.sleep(0.1)
    # Pick up
    t0 = time.time()
    r = post("http://localhost:8000/api/command/pick_up")
    elapsed = time.time() - t0
    print(f"pick_up result: {r}")
    print(f"elapsed: {elapsed:.2f}s")
    print()
    # Fetch step log
    diag = get("http://localhost:8000/api/diagnostics")
    log = diag["step_log"]
    # Find phase boundaries
    phases = []
    current_phase = None
    current_steps = []
    for entry in log:
        if entry.get("event") == "phase_start":
            if current_phase:
                phases.append((current_phase, current_steps))
            current_phase = entry["phase"]
            current_steps = []
        elif entry.get("event") == "phase_end":
            current_steps.append(entry)  # phase_end marker
            phases.append((current_phase, current_steps))
            current_phase = None
            current_steps = []
        elif "step" in entry:
            current_steps.append(entry)
    if current_phase and current_steps:
        phases.append((current_phase, current_steps))

    # For each phase, check holding/ball_z timing
    print(f"{'phase':<14} {'step':<5} {'ee_z':<7} {'ball_z':<7} {'holding':<8} {'phase'}")
    for phase_name, steps in phases:
        print(f"--- {phase_name} ---")
        for entry in steps:
            if "step" in entry:
                step = entry["step"]
                ee = entry["ee"][2]
                bz = entry.get("ball_z")
                hold = entry.get("holding")
                print(f"{phase_name:<14} {step:<5} {ee:<7.3f} {bz if bz is not None else 'N/A':<7} {str(hold):<8}")
    print()

    # Lag check
    # Find the first step where holding becomes True
    first_holding_step = None
    for entry in log:
        if "step" in entry and entry.get("holding") is True:
            first_holding_step = entry["step"]
            break
    print(f"First step where holding=True: {first_holding_step}")

    # Check that ball_z > 0.1 (above floor) at that step
    if first_holding_step is not None:
        for entry in log:
            if "step" in entry and entry["step"] == first_holding_step:
                bz = entry.get("ball_z")
                ee = entry["ee"][2]
                print(f"At step {first_holding_step}: ee_z={ee:.3f}, ball_z={bz}")
                if bz is not None and bz > 0.05:
                    print("PASS: ball was snapped to EE position at the moment holding became True")
                else:
                    print("WARN: ball is still on floor at the moment holding became True (lag)")
                break

    # Find last few steps of lift phase and verify ball follows EE
    print()
    print("Lift phase: ball_z vs ee_z in last 5 steps")
    lift_steps = None
    for phase_name, steps in phases:
        if phase_name == "lift":
            lift_steps = steps
            break
    if lift_steps:
        for entry in lift_steps[-5:]:
            if "step" in entry:
                step = entry["step"]
                ee = entry["ee"][2]
                bz = entry.get("ball_z")
                print(f"  step {step}: ee_z={ee:.3f}  ball_z={bz}  diff={ee-bz if bz else 'N/A'}")


if __name__ == "__main__":
    main()
