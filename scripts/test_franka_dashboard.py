"""End-to-end test of the Franka dashboard: reset -> pick_up -> drop -> drop_in_bucket -> reset.

Sends each command via the HTTP API, polls /api/state until done, and prints
the result. Run after starting the dashboard.
"""
import json
import time
import urllib.request
import urllib.error


def post(url):
    req = urllib.request.Request(url, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get_state():
    with urllib.request.urlopen("http://localhost:8000/api/state", timeout=10) as r:
        return json.loads(r.read())


def wait_state(target_state, timeout=60):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        s = get_state()
        if s["state"] == target_state and s.get("last_result"):
            return s
        last = s
        time.sleep(0.5)
    return last or {}


def wait_log_change(prev_count, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = get_state()
        if len(s.get("log", [])) > prev_count:
            return s
        time.sleep(0.3)
    return get_state()


def main():
    print("=" * 60)
    print("FRANKA DASHBOARD E2E TEST")
    print("=" * 60)
    print()
    s = get_state()
    print(f"Initial state: {s['state']}, ball={s['ball_pos']}, bucket={s['bucket_pos']}")
    print(f"Loaded model: {s.get('ckpt')}, success_rate={s.get('success_rate')}")
    print()

    # Test 1: Reset
    print("--- TEST 1: Reset (randomize ball, no bucket change) ---")
    r = post("http://localhost:8000/api/reset")
    print(f"  reset response: {r}")
    s = get_state()
    print(f"  -> state={s['state']}, ball={s['ball_pos']}")
    assert s["state"] == "idle", f"expected idle, got {s['state']}"
    print("  PASS")
    print()

    # Test 2: Set bucket
    print("--- TEST 2: Set bucket to (0.30, -0.40) ---")
    r = urllib.request.Request(
        "http://localhost:8000/api/set_bucket",
        data=json.dumps({"x": 0.30, "y": -0.40}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(r, timeout=30) as resp:
        print(f"  set_bucket response: {resp.read().decode()}")
    s = get_state()
    print(f"  -> bucket={s['bucket_pos']}")
    assert abs(s["bucket_pos"][0] - 0.30) < 0.01
    assert abs(s["bucket_pos"][1] - (-0.40)) < 0.01
    print("  PASS")
    print()

    # Test 3: Pick up (with model in loop)
    print("--- TEST 3: Pick up (model inference) ---")
    prev_log_count = len(s.get("log", []))
    t0 = time.time()
    r = post("http://localhost:8000/api/command/pick_up")
    elapsed = time.time() - t0
    print(f"  pick_up response: {r}  (took {elapsed:.1f}s)")
    s = get_state()
    print(f"  -> state={s['state']}, holding={s['holding']}, last_result={s['last_result']}")
    if s["state"] == "holding":
        print("  PASS (model successfully grasped the ball)")
        # Test 4: Drop in bucket
        print()
        print("--- TEST 4: Drop in bucket (model inference) ---")
        prev_log_count = len(s.get("log", []))
        t0 = time.time()
        r = post("http://localhost:8000/api/command/drop_in_bucket")
        elapsed = time.time() - t0
        print(f"  drop_in_bucket response: {r}  (took {elapsed:.1f}s)")
        s = get_state()
        print(f"  -> state={s['state']}, ball={s['ball_pos']}, last_result={s['last_result']}")
        print("  PASS" if s["state"] == "idle" else "  PARTIAL: state machine OK but ball may not be in bucket")
    else:
        print("  FAIL: model did not grasp ball (10% expected success rate, this can fail)")
        # Test 4: Drop (should fail since not holding)
        print()
        print("--- TEST 4: Drop (should be rejected - not holding) ---")
        r = post("http://localhost:8000/api/command/drop")
        print(f"  drop response: {r}")
        s = get_state()
        if s["state"] == "idle" and not s["holding"]:
            print("  PASS (correctly rejected drop since not holding)")
        else:
            print(f"  UNEXPECTED: state={s['state']}, holding={s['holding']}")
    print()

    # Test 5: Reset again
    print("--- TEST 5: Reset (randomize ball, default bucket) ---")
    r = post("http://localhost:8000/api/reset")
    print(f"  reset response: {r}")
    s = get_state()
    print(f"  -> state={s['state']}, ball={s['ball_pos']}, bucket={s['bucket_pos']}")
    assert s["state"] == "idle"
    print("  PASS")
    print()

    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    s = get_state()
    print(f"Final state: {s['state']}, ball={s['ball_pos']}, bucket={s['bucket_pos']}")
    print(f"Action log: {len(s['log'])} entries")
    for entry in s["log"][-5:]:
        print(f"  - {entry}")


if __name__ == "__main__":
    main()
