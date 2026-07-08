"""E2E test of all four dashboard functions: reset, pick_up, drop, drop_in_bucket.

For each function:
- Asserts the state-machine transitions correctly (idle -> task_running -> idle/holding)
- Asserts the post-condition (state, holding, ball_pos)
- Captures a frame so we can eyeball the result
- Reports PASS/FAIL with diagnostics

Usage:
    1. Make sure the dashboard server is running at http://127.0.0.1:8000
    2. python scripts/e2e_all_functions.py
"""
import json
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8000"
OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\e2e_final")
OUT.mkdir(parents=True, exist_ok=True)


def post(p, d):
    return json.loads(urllib.request.urlopen(
        urllib.request.Request(f"{BASE}{p}", json.dumps(d).encode(), {"Content-Type": "application/json"}),
        timeout=30,
    ).read())


def get(p):
    return json.loads(urllib.request.urlopen(f"{BASE}{p}", timeout=10).read())


def wait_done(timeout=60):
    end = time.time() + timeout
    last = {}
    while time.time() < end:
        last = get("/franka/api/state")
        if last.get("state") != "task_running":
            return last
        time.sleep(0.2)
    return last


def capture(name):
    with urllib.request.urlopen(f"{BASE}/franka/api/scene_image", timeout=10) as r:
        img = Image.open(BytesIO(r.read())).convert("RGB")
    img.save(OUT / f"{name}.png")
    return img


def red_in_image(img, bbox):
    """Count reddish pixels within a bbox (x1,y1,x2,y2)."""
    arr = np.array(img)
    sub = arr[bbox[1]:bbox[3], bbox[0]:bbox[2]]
    R, G, B = sub[..., 0], sub[..., 1], sub[..., 2]
    m = (R > 120) & (R - G > 30) & (R - B > 30)
    return int(m.sum())


def assert_close(actual, expected, tol, label):
    if isinstance(actual, list):
        actual = np.array(actual)
    if isinstance(expected, list):
        expected = np.array(expected)
    diff = np.linalg.norm(np.array(actual) - np.array(expected))
    ok = diff <= tol
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {label}: actual={actual} expected={expected} diff={diff:.3f}m tol={tol:.3f}m")
    return ok


def main():
    results = {"pass": [], "fail": []}

    print("=" * 70)
    print("E2E TEST: all dashboard functions")
    print("=" * 70)

    # ======== TEST 1: reset ========
    print("\n[1] reset (randomize_ball, fixed bucket)")
    r = post("/franka/api/command/reset", {"randomize_ball": True, "bucket_x": 0.40, "bucket_y": -0.55})
    s = wait_done(10)
    ball = s["ball_pos"]; bucket = s["bucket_pos"]
    in_range = (0.35 <= ball[0] <= 0.65) and (-0.25 <= ball[1] <= 0.25) and abs(ball[2] - 0.045) < 0.001
    ok = (s["state"] == "idle") and (not s["holding"]) and in_range and (abs(bucket[0] - 0.40) < 0.001) and (abs(bucket[1] + 0.55) < 0.001)
    print(f"  state=idle? {s['state']=='idle'} holding=False? {not s['holding']}")
    print(f"  ball in random range? {in_range} ball={ball}")
    print(f"  bucket at (0.40,-0.55)? {abs(bucket[0]-0.40)<0.001 and abs(bucket[1]+0.55)<0.001}")
    print(f"  {'PASS' if ok else 'FAIL'}: reset")
    (results["pass" if ok else "fail"]).append("reset")
    starting_ball = ball

    # ======== TEST 2: pick_up from random floor ========
    print("\n[2] pick_up from floor")
    post("/franka/api/command/pick_up", {})
    s = wait_done(45)
    p1 = capture("01_after_pickup")
    ball = s["ball_pos"]; ee = s["ee_pos"]
    # Ball should be approximately at EE + (0,0,0.05)
    expected_ball = [ee[0], ee[1], ee[2] + 0.05]
    ok_holding = s["state"] == "holding" and s["holding"]
    ok_at_ee = assert_close(ball, expected_ball, 0.10, "ball at ee+0.05")
    ok = ok_holding and ok_at_ee
    print(f"  state=holding? {s['state']=='holding'} holding=True? {s['holding']}")
    print(f"  {'PASS' if ok else 'FAIL'}: pick_up from floor")
    (results["pass" if ok else "fail"]).append("pick_up_from_floor")

    # ======== TEST 3: drop (plain drop on floor) ========
    print("\n[3] drop (release on floor, NOT in bucket)")
    post("/franka/api/command/drop", {})
    s = wait_done(30)
    p2 = capture("02_after_drop")
    ball = s["ball_pos"]
    # Ball should be at floor level at EE's xy
    on_floor = abs(ball[2] - 0.045) < 0.01
    ok_idle = s["state"] == "idle" and not s["holding"]
    print(f"  state=idle? {s['state']=='idle'} holding=False? {not s['holding']}")
    print(f"  ball on floor (z=0.045)? {on_floor} ball_z={ball[2]:.3f}")
    ok = ok_idle and on_floor
    print(f"  {'PASS' if ok else 'FAIL'}: drop on floor")
    (results["pass" if ok else "fail"]).append("drop")

    # ======== TEST 4: pick_up from the dropped position ========
    print("\n[4] pick_up from dropped position")
    post("/franka/api/command/pick_up", {})
    s = wait_done(45)
    ball = s["ball_pos"]
    p3 = capture("03_pickup_again")
    ok_holding = s["state"] == "holding" and s["holding"]
    ok_re_grasp = assert_close(ball[2], (s["ee_pos"][2] + 0.05), 0.10, "ball follows ee")
    ok = ok_holding and ok_re_grasp
    print(f"  {'PASS' if ok else 'FAIL'}: pick_up from dropped position")
    (results["pass" if ok else "fail"]).append("pick_up_again")

    # ======== TEST 5: drop_in_bucket ========
    print("\n[5] drop_in_bucket (place in bucket, then 4-phase lift)")
    post("/franka/api/command/drop_in_bucket", {})
    s = wait_done(60)
    ball = s["ball_pos"]; ee = s["ee_pos"]
    p4 = capture("04_drop_in_bucket")
    # Ball should be at bucket (0.4, -0.55, 0.04)
    in_bucket = (abs(ball[0] - 0.4) < 0.01) and (abs(ball[1] + 0.55) < 0.01) and (abs(ball[2] - 0.04) < 0.01)
    ok_idle = s["state"] == "idle" and not s["holding"]
    # EE should be at HOME (within tolerance)
    home = np.array([0.554, 0.0, 0.625])
    ok_ee_home = float(np.linalg.norm(np.array(ee) - home)) < 0.05
    print(f"  ball in bucket (0.4,-0.55,0.04)? {in_bucket} ball={ball}")
    print(f"  state=idle? {s['state']=='idle'} holding=False? {not s['holding']}")
    print(f"  ee at HOME? {ok_ee_home} ee={ee}")
    ok = in_bucket and ok_idle and ok_ee_home
    print(f"  {'PASS' if ok else 'FAIL'}: drop_in_bucket")
    (results["pass" if ok else "fail"]).append("drop_in_bucket")

    # Check the lift log shows 4 phases (above, into, clear, home)
    last_log = s["log"][-1] if s["log"] else ""
    has_4_phases = all(p in last_log for p in ["above", "into", "clear", "home"])
    print(f"  log shows 4-phase lift? {has_4_phases} log_entry='{last_log}'")
    if has_4_phases:
        results["pass"].append("4_phase_lift")
    else:
        results["fail"].append("4_phase_lift")

    # ======== TEST 6: pick_up FROM bucket (the previously-buggy case) ========
    print("\n[6] pick_up FROM bucket (the previously-buggy 'drops and re-picks' case)")
    pre = get("/franka/api/state")
    print(f"  pre-pickup: ball={pre['ball_pos']} state={pre['state']} holding={pre['holding']}")
    post("/franka/api/command/pick_up", {})
    s = wait_done(45)
    p5 = capture("05_pickup_from_bucket")
    ball = s["ball_pos"]; ee = s["ee_pos"]
    expected_ball = [ee[0], ee[1], ee[2] + 0.05]
    ok_holding = s["state"] == "holding" and s["holding"]
    ok_at_ee = assert_close(ball, expected_ball, 0.10, "ball at ee+0.05 after pickup from bucket")
    # Ball should NOT be at the bucket anymore (it was picked up)
    ball_moved_away = (abs(ball[0] - 0.4) > 0.05) or (abs(ball[1] + 0.55) > 0.05)
    ok = ok_holding and ok_at_ee and ball_moved_away
    print(f"  ball moved away from bucket? {ball_moved_away} ball={ball}")
    print(f"  {'PASS' if ok else 'FAIL'}: pick_up FROM bucket (no drop-and-repick)")
    (results["pass" if ok else "fail"]).append("pick_up_from_bucket")

    # ======== TEST 7: reset (no randomize, deterministic) ========
    print("\n[7] reset (no randomize, fixed position)")
    post("/franka/api/command/reset", {"randomize_ball": False, "bucket_x": 0.30, "bucket_y": -0.40})
    s = wait_done(10)
    ball = s["ball_pos"]; bucket = s["bucket_pos"]
    # Without randomize, ball stays where it was (or default if first reset)
    ok_idle = s["state"] == "idle" and not s["holding"]
    bucket_moved = (abs(bucket[0] - 0.30) < 0.001) and (abs(bucket[1] + 0.40) < 0.001)
    ok = ok_idle and bucket_moved
    print(f"  bucket moved to (0.30,-0.40)? {bucket_moved} bucket={bucket}")
    print(f"  {'PASS' if ok else 'FAIL'}: reset deterministic")
    (results["pass" if ok else "fail"]).append("reset_deterministic")

    # ======== TEST 8: bucket slider (move bucket, ball stays) ========
    print("\n[8] /franka/api/set_bucket (slider-like, no randomize)")
    post("/franka/api/set_bucket", {"x": 0.50, "y": -0.30})
    s = wait_done(10)
    bucket = s["bucket_pos"]
    ok = (abs(bucket[0] - 0.50) < 0.001) and (abs(bucket[1] + 0.30) < 0.001)
    print(f"  bucket at (0.50,-0.30)? {ok} bucket={bucket}")
    print(f"  {'PASS' if ok else 'FAIL'}: set_bucket slider")
    (results["pass" if ok else "fail"]).append("set_bucket")

    # ======== Summary ========
    print("\n" + "=" * 70)
    print(f"RESULTS: {len(results['pass'])} pass, {len(results['fail'])} fail")
    print("=" * 70)
    for r in results["pass"]:
        print(f"  PASS: {r}")
    for r in results["fail"]:
        print(f"  FAIL: {r}")
    print(f"\nFrames: {OUT}")
    return 0 if not results["fail"] else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
