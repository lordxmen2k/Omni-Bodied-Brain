"""Stress test pick-up pipeline with diagnostic telemetry.

Per trial, captures:
  - ball position (random within workspace)
  - pass/fail, final dist, step count for each phase
  - per-step joint pin events (cumulative pin-time per joint, distinguishing brief grazes from persistent pins)
  - target's distance from base origin
  - whether phase was a threshold-success or step-budget-exhaustion
"""
import json
import time
import urllib.request
import numpy as np
from collections import Counter


def post(url, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def analyze_pins(step_log):
    """Per joint, count: total steps pinned, longest consecutive pin streak, last step pinned."""
    if not step_log:
        return {}
    by_joint = {j: {"total": 0, "longest_streak": 0, "last_step": None, "current_streak": 0} for j in range(7)}
    for entry in step_log:
        if "step" not in entry:
            continue
        step = entry["step"]
        pinned = entry.get("pinned", [])
        for j in range(7):
            if j in pinned:
                by_joint[j]["total"] += 1
                by_joint[j]["current_streak"] += 1
                by_joint[j]["longest_streak"] = max(by_joint[j]["longest_streak"],
                                                    by_joint[j]["current_streak"])
                by_joint[j]["last_step"] = step
            else:
                by_joint[j]["current_streak"] = 0
    return by_joint


def main():
    print("=" * 75)
    print("FRANKA PICK-UP STRESS TEST (10 trials, random ball)")
    print("=" * 75)
    results = []
    for trial in range(10):
        # Reset (random ball)
        post("http://localhost:8000/api/command/reset")
        time.sleep(0.3)
        s = get("http://localhost:8000/api/state")
        ball = s["ball_pos"]
        target_dist = np.linalg.norm(ball[:2])  # XY distance from base
        # Clear diagnostics
        post("http://localhost:8000/api/diagnostics/clear")
        time.sleep(0.1)
        # Pick up
        t0 = time.time()
        r = post("http://localhost:8000/api/command/pick_up")
        elapsed = time.time() - t0
        s = get("http://localhost:8000/api/state")
        log_entry = s["log"][-1] if s["log"] else ""
        # Parse descend and lift dists
        descend_dist = None
        lift_dist = None
        if "descend=" in log_entry:
            try:
                descend_dist = float(log_entry.split("descend=")[1].split("m")[0].split(",")[0])
            except (ValueError, IndexError):
                pass
        if "lift=" in log_entry:
            try:
                lift_dist = float(log_entry.split("lift=")[1].split("m")[0].split(",")[0])
            except (ValueError, IndexError):
                pass
        grasped = s["state"] == "holding"
        # Fetch step log
        diag = get("http://localhost:8000/api/diagnostics")
        step_log = diag["step_log"]
        # Per-phase outcomes
        phase_results = {}
        for entry in step_log:
            if entry.get("event") == "phase_end":
                phase_results[entry["phase"]] = {
                    "reached": entry["reached"],
                    "step": entry["step"],
                    "dist": entry["dist"],
                }
        # Pin analysis
        pin_stats = analyze_pins(step_log)
        # Find any persistent pin (>=5 consecutive steps) in any joint
        persistent_pins = {j: stats for j, stats in pin_stats.items()
                            if stats["longest_streak"] >= 5}
        # Drop ball if grasped
        if grasped:
            post("http://localhost:8000/api/command/drop")
        results.append({
            "trial": trial,
            "ball": [round(ball[0], 2), round(ball[1], 2)],
            "target_dist": round(target_dist, 2),
            "grasped": grasped,
            "descend_dist": descend_dist,
            "lift_dist": lift_dist,
            "lift_drift_mm": (lift_dist - descend_dist) * 1000 if (descend_dist and lift_dist) else None,
            "phase_results": phase_results,
            "persistent_pins": persistent_pins,
            "elapsed": round(elapsed, 1),
        })
        # Format for printing
        desc = f"descend={descend_dist}m" if descend_dist is not None else "descend=N/A"
        lift = f"lift={lift_dist}m" if lift_dist is not None else "lift=N/A"
        drift = f"drift={(lift_dist-descend_dist)*1000:.0f}mm" if (descend_dist and lift_dist) else "drift=N/A"
        pp = f"persistent_pins={list(persistent_pins.keys())}" if persistent_pins else "no persistent pins"
        print(f"t{trial}: ball=({ball[0]:+.2f},{ball[1]:+.2f}) tgt_dist={target_dist:.2f}  "
              f"grasped={grasped}  {desc}  {lift}  {drift}  {pp}  t={elapsed:.1f}s")

    print()
    print("=" * 75)
    print("SUMMARY")
    print("=" * 75)
    n = len(results)
    n_grasped = sum(1 for r in results if r["grasped"])
    print(f"Grasp success rate: {n_grasped}/{n} = {n_grasped*100//n}%")
    if n_grasped > 0:
        grasped = [r for r in results if r["grasped"]]
        drifts = [r["lift_drift_mm"] for r in grasped if r["lift_drift_mm"] is not None]
        if drifts:
            print(f"Lift drift (mm):  avg={sum(drifts)/len(drifts):.1f}  min={min(drifts):.1f}  max={max(drifts):.1f}")
        times = [r["elapsed"] for r in results]
        print(f"Time (s):         avg={sum(times)/len(times):.1f}  min={min(times):.1f}  max={max(times):.1f}")

    # Failure analysis: cluster by target_dist
    print()
    print("=" * 75)
    print("FAILURE CLUSTERING (if any)")
    print("=" * 75)
    failures = [r for r in results if not r["grasped"]]
    if not failures:
        print("No failures — controller is robust across the tested workspace.")
    else:
        for r in failures:
            print(f"trial {r['trial']}: ball=({r['ball'][0]},{r['ball'][1]}) target_dist={r['target_dist']}  "
                  f"phases: {r['phase_results']}  persistent_pins: {list(r['persistent_pins'].keys())}")


if __name__ == "__main__":
    main()
