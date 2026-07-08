"""E2E test of the quadruped dashboard:
1. State is idle, robot at start, facing forward
2. Click START -> walks to finish, lies down
3. Click TURN AROUND -> stands, rotates 180°, walks back
4. Click RESET -> back to start, facing forward

Saves frames at each major transition.
"""
import json
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8000/quadruped"
OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\quadruped_e2e")
OUT.mkdir(parents=True, exist_ok=True)


def post(path, payload=None):
    body = json.dumps(payload or {}).encode()
    req = urllib.request.Request(f"{BASE}{path}", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
        return json.loads(r.read())


def wait_state(target_states, timeout=60):
    """Wait until state is one of the target states."""
    end = time.time() + timeout
    last = {}
    while time.time() < end:
        last = get("/api/state")
        if last.get("state") in target_states:
            return last
        time.sleep(0.3)
    return last


def capture(name):
    with urllib.request.urlopen(f"{BASE}/api/scene_image", timeout=10) as r:
        img = Image.open(BytesIO(r.read())).convert("RGB")
    img.save(OUT / f"{name}.png")
    return img


def assert_close(a, b, tol, label):
    diff = float(np.linalg.norm(np.array(a) - np.array(b)))
    ok = diff <= tol
    print(f"  [{'OK ' if ok else 'FAIL'}] {label}: a={a} b={b} diff={diff:.3f}")
    return ok


def main():
    results = {"pass": [], "fail": []}

    print("=" * 70)
    print("QUADRUPED E2E: start -> belly -> turn_around -> reset")
    print("=" * 70)

    # ======== TEST 1: initial state ========
    print("\n[1] initial state")
    s = get("/api/state")
    print(f"  state={s['state']} base={s['base_pos']} facing={s['facing_forward']} on_belly={s['on_belly']}")
    ok = (s["state"] == "idle") and s["facing_forward"] and not s["on_belly"]
    ok = ok and assert_close(s["base_pos"][:2], [0.0, 0.0], 0.05, "base at start")
    capture("01_idle_at_start")
    (results["pass" if ok else "fail"]).append("initial_state")

    # ======== TEST 2: START -> walk + belly down ========
    print("\n[2] START command (walk to finish, lie down)")
    post("/api/command/start", {})
    # First wait for walking state to confirm command started
    s_mid = wait_state(["walking"], timeout=10)
    print(f"  entered walking state: {s_mid['state']}")
    capture("02_walking")
    # Then wait for completion (belly_down)
    s = wait_state(["belly_down"], timeout=120)
    print(f"  final: state={s['state']} base={s['base_pos']} on_belly={s['on_belly']}")
    capture("03_at_finish_belly")
    ok = (s["state"] == "belly_down") and s["on_belly"]
    # Base should be near finish (5, 0)
    ok = ok and assert_close(s["base_pos"][:2], [5.0, 0.0], 0.5, "base near finish")
    # z should be near BELLY_Z=0.10
    ok = ok and (abs(s["base_pos"][2] - 0.10) < 0.05)
    (results["pass" if ok else "fail"]).append("start_walk_belly")

    # ======== TEST 3: TURN AROUND -> stand, rotate, walk back ========
    print("\n[3] TURN AROUND command (stand, rotate 180°, walk back)")
    post("/api/command/turn_around", {})
    s_mid = wait_state(["standing_up", "turning", "walking_back"], timeout=10)
    print(f"  entered: {s_mid['state']}")
    capture("04_turning")
    # Wait for completion (idle again)
    s = wait_state(["idle"], timeout=120)
    print(f"  final: state={s['state']} base={s['base_pos']} facing_forward={s['facing_forward']} on_belly={s['on_belly']}")
    capture("05_back_at_start")
    ok = (s["state"] == "idle") and (not s["on_belly"]) and s["facing_forward"]
    ok = ok and assert_close(s["base_pos"][:2], [0.0, 0.0], 0.5, "base back at start")
    (results["pass" if ok else "fail"]).append("turn_around")

    # ======== TEST 4: walk forward again, then RESET mid-walk ========
    print("\n[4] START again, then RESET mid-walk")
    post("/api/command/start", {})
    time.sleep(2)  # let it walk a bit
    s_mid = get("/api/state")
    print(f"  mid-walk: base={s_mid['base_pos']} state={s_mid['state']}")
    post("/api/command/reset", {})
    s = wait_state(["idle"], timeout=15)
    print(f"  after reset: state={s['state']} base={s['base_pos']} facing={s['facing_forward']}")
    capture("06_after_reset")
    ok = (s["state"] == "idle") and s["facing_forward"] and (not s["on_belly"])
    ok = ok and assert_close(s["base_pos"][:2], [0.0, 0.0], 0.05, "base at start after reset")
    (results["pass" if ok else "fail"]).append("reset")

    # ======== Summary ========
    print("\n" + "=" * 70)
    print(f"RESULTS: {len(results['pass'])} pass, {len(results['fail'])} fail")
    print("=" * 70)
    for r in results["pass"]:
        print(f"  PASS: {r}")
    for r in results["fail"]:
        print(f"  FAIL: {r}")
    print(f"\nFrames: {OUT}")
    print(f"\nFinal log:")
    s = get("/api/state")
    for line in s["log"]:
        print(f"  {line}")
    return 0 if not results["fail"] else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())