"""Verify wall height fix + vertical-clear lift fix.
- Pick up ball
- Drop in bucket
- Capture image at end (state=idle, ball in bucket, ee at home)
- Check that red pixels are present in the image (ball visible)
- Check that lift went through 5 phases (above, into, clear, home) not 3
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from io import BytesIO

BASE = "http://127.0.0.1:8000"


def post(path: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"{BASE}{path}", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def get(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
        return json.loads(r.read())


def wait_done(timeout: float = 30.0) -> dict:
    """Wait until no command is running (state != 'task_running')."""
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        last = get("/franka/api/state")
        if last.get("state") != "task_running":
            return last
        time.sleep(0.25)
    raise TimeoutError(f"state stayed in task_running, last={last}")


def get_image(path: str) -> Image.Image:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
        return Image.open(BytesIO(r.read()))


def main() -> int:
    out_dir = Path("G:/AI_Research_Only/Robot Brain/omnibrain/logs/verify_lift_fix")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reset
    print("=== reset ===")
    post("/franka/api/command/reset", {"randomize_ball": True, "bucket_x": 0.40, "bucket_y": -0.55})
    state = wait_done(10)
    print(f"after reset: ball={state['ball_pos']} bucket={state['bucket_pos']}")

    # 2. Pick up
    print("=== pick_up ===")
    post("/franka/api/command/pick_up", {})
    state = wait_done(45)
    print(f"after pick_up: state={state['state']} holding={state['holding']} ball={state['ball_pos']}")

    # 3. Drop in bucket
    print("=== drop_in_bucket ===")
    post("/franka/api/command/drop_in_bucket", {})
    state = wait_done(60)
    print(f"after drop_in_bucket: state={state['state']} holding={state['holding']} ball={state['ball_pos']} ee={state['ee_pos']}")
    print(f"log entries: {state['log']}")

    # 4. Capture image and check for red pixels
    print("=== capture ===")
    img = get_image("/franka/api/scene_image").convert("RGB")
    img.save(out_dir / "after_drop_in_bucket.png")
    print(f"image saved to {out_dir/'after_drop_in_bucket.png'} size={img.size}")

    arr = np.array(img)
    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    red_mask = (R > 150) & (R - G > 50) & (R - B > 50)
    n_red = int(red_mask.sum())
    print(f"red pixels (R>150, R-G>50, R-B>50): {n_red}")

    # Also count "reddish" relaxed
    relaxed_mask = (R - G > 30) & (R - B > 30)
    n_relaxed = int(relaxed_mask.sum())
    print(f"relaxed reddish pixels: {n_relaxed}")

    if n_red > 30:
        ys, xs = np.where(red_mask)
        print(f"red centroid: x={xs.mean():.1f}, y={ys.mean():.1f}, bbox x=[{xs.min()},{xs.max()}], y=[{ys.min()},{ys.max()}]")
    elif n_relaxed > 30:
        ys, xs = np.where(relaxed_mask)
        print(f"relaxed-red centroid: x={xs.mean():.1f}, y={ys.mean():.1f}")

    # 5. Verify lift motion had the "clear" phase
    diag = get("/franka/api/diagnostics")
    phases = diag.get("phases", [])
    phase_names = [p.get("phase", "?") for p in phases]
    print(f"\nphase sequence: {phase_names}")

    expected_phases = ["bucket_above", "bucket_into", "bucket_clear", "bucket_home"]
    missing = [p for p in expected_phases if p not in phase_names]
    if missing:
        print(f"FAIL: missing phases: {missing}")
    else:
        print(f"OK: all 4 phases present")

    # 6. Summary
    print("\n=== SUMMARY ===")
    ok_visible = n_red > 30
    ok_phases = not missing
    print(f"ball visible in bucket: {'YES' if ok_visible else 'NO'} ({n_red} red px)")
    print(f"lift has 4 phases (clear+home): {'YES' if ok_phases else 'NO'}")
    return 0 if (ok_visible and ok_phases) else 1


if __name__ == "__main__":
    sys.exit(main())
