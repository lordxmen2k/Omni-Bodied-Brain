"""Capture mid-walk-back frames to verify robot faces direction of motion."""
import time
import urllib.request
import json
from pathlib import Path

OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\walk_back_test")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8000/quadruped"


def post(p, d=None):
    body = json.dumps(d or {}).encode()
    req = urllib.request.Request(f"{BASE}{p}", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def get(p):
    with urllib.request.urlopen(f"{BASE}{p}", timeout=10) as r:
        return json.loads(r.read())


def save_img(name):
    with urllib.request.urlopen(f"{BASE}/api/scene_image", timeout=10) as r:
        data = r.read()
    (OUT / f"{name}.png").write_bytes(data)


def wait(targets, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        s = get("/api/state")
        if s["state"] in targets:
            return s
        time.sleep(0.5)
    return get("/api/state")


# Reset, then start, wait for belly, then turn_around
post("/api/command/reset")
wait(["idle"], 15)
post("/api/command/start")
s = wait(["belly_down"], 90)
print(f"at finish (belly): pos={s['base_pos']} facing={s['facing_forward']} on_belly={s['on_belly']}")
save_img("01_belly_at_finish")

# Trigger turn_around
post("/api/command/turn_around")

# Capture frames during walking_back
for i in range(15):
    time.sleep(2)
    s = get("/api/state")
    yaw_deg = s['base_yaw'] * 180 / 3.14159
    print(f"  t={i*2:.1f}s state={s['state']} pos={s['base_pos']} yaw={yaw_deg:.0f}° facing_forward={s['facing_forward']}")
    save_img(f"02_walkback_{i:02d}")

s = wait(["idle"], 60)
yaw_deg = s['base_yaw'] * 180 / 3.14159
print(f"\nfinal: pos={s['base_pos']} yaw={yaw_deg:.0f}° facing={s['facing_forward']}")
save_img("03_final_at_start")