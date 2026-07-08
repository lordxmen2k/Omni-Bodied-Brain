"""Test pick_up FROM bucket (after drop_in_bucket left the ball there).
Captures multiple frames so the user can see the full motion and confirm
no 'drops it and re-picks it up again' behavior."""
import json
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

BASE = "http://127.0.0.1:8000"
OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\pickup_from_bucket")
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


def count_red(img):
    arr = np.array(img)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    m = (R > 150) & (R - G > 30) & (R - B > 30)
    n = int(m.sum())
    if n > 0:
        ys, xs = np.where(m)
        return n, (xs.mean(), ys.mean())
    return 0, None


def main():
    print("=== STEP 1: reset ===")
    r = post("/franka/api/command/reset", {"randomize_ball": True, "bucket_x": 0.40, "bucket_y": -0.55})
    s = wait_done(10)
    print(f"  ball={s['ball_pos']} state={s['state']}")

    print("=== STEP 2: pick up from random pos ===")
    post("/franka/api/command/pick_up", {})
    s = wait_done(45)
    print(f"  state={s['state']} holding={s['holding']} ball={s['ball_pos']}")

    print("=== STEP 3: drop in bucket (places ball at bucket) ===")
    post("/franka/api/command/drop_in_bucket", {})
    s = wait_done(60)
    print(f"  state={s['state']} ball={s['ball_pos']} ee={s['ee_pos']}")
    img_after_dib = capture("01_ball_in_bucket")
    n, c = count_red(img_after_dib)
    print(f"  red pixels in bucket frame: {n} centroid={c}")

    print("=== STEP 4: confirm ball is in bucket, then pick up FROM bucket ===")
    pre_state = get("/franka/api/state")
    print(f"  pre-pickup: ball={pre_state['ball_pos']} state={pre_state['state']} holding={pre_state['holding']}")

    post("/franka/api/command/pick_up", {})

    # Sample mid-motion
    motion_samples = []
    for i in range(8):
        time.sleep(1.5)
        mid = get("/franka/api/state")
        img = capture(f"02_mid_pickup_{i:02d}")
        n, c = count_red(img)
        motion_samples.append({
            "i": i, "elapsed_s": (i + 1) * 1.5,
            "state": mid["state"], "holding": mid["holding"],
            "ball": mid["ball_pos"], "ee": mid["ee_pos"],
            "red_px": n, "red_centroid": c,
        })
        print(f"  t={motion_samples[-1]['elapsed_s']:.1f}s state={mid['state']} holding={mid['holding']} ball={mid['ball_pos']} red={n}")

    s = wait_done(60)
    img_final = capture("03_after_pickup")
    n, c = count_red(img_final)
    print(f"  final: state={s['state']} holding={s['holding']} ball={s['ball_pos']} ee={s['ee_pos']} red_px={n}")

    # Save log
    log_data = {
        "pre_pickup": pre_state,
        "motion_samples": motion_samples,
        "final_state": s,
        "log": s["log"],
    }
    (OUT / "trace.json").write_text(json.dumps(log_data, indent=2, default=str))

    # Check no "drops it" event
    print()
    print("=== CHECKS ===")
    issue = False
    # 1. Final state should be holding
    if s["state"] != "holding":
        print(f"  FAIL: final state should be 'holding', got '{s['state']}'")
        issue = True
    else:
        print("  OK: final state = holding (ball was picked up)")
    # 2. Final ball should be at EE+0.05 = approximate HOME+0.05
    home = np.array([0.554, 0.0, 0.625])
    expected_ball = home + np.array([0, 0, 0.05])
    ball = np.array(s["ball_pos"])
    dist_to_home_plus_5cm = float(np.linalg.norm(ball - expected_ball))
    print(f"  ball distance to HOME+5cm: {dist_to_home_plus_5cm:.3f}m (should be small)")
    if dist_to_home_plus_5cm > 0.15:
        print(f"  FAIL: ball is not near HOME+5cm (ball={ball.tolist()})")
        issue = True
    else:
        print(f"  OK: ball is at expected held position")
    # 3. No "ball in bucket" frames mid-motion (would mean it dropped)
    drops_seen = [m for m in motion_samples if m["red_centroid"] is not None
                  and 290 < m["red_centroid"][0] < 320 and 340 < m["red_centroid"][1] < 370]
    if drops_seen:
        print(f"  NOTE: red centroid in bucket-region on {len(drops_seen)}/{len(motion_samples)} mid-frames")
    else:
        print(f"  OK: no ball-in-bucket centroids during pickup (no 'drop and re-pick')")
    print()
    print(f"frames written to {OUT}")
    return 1 if issue else 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
