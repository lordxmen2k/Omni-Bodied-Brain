"""Capture full sequence: idle -> walking -> belly_down -> reset."""
import time
import urllib.request
import json
from pathlib import Path

OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\quadruped_e2e_frames")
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


# Reset
post("/api/command/reset", {})
time.sleep(2)
save_img("01_idle_at_start")

# Start walking
post("/api/command/start", {})

# Capture mid-walk frames
time.sleep(2)
save_img("02_walking_early")
time.sleep(3)
save_img("03_walking_mid")
time.sleep(3)
save_img("04_walking_late")

# Wait for belly_down state
deadline = time.time() + 90
while time.time() < deadline:
    s = get("/api/state")
    if s["state"] == "belly_down":
        break
    time.sleep(0.5)
save_img("05_belly_at_finish")
s = get("/api/state")
print(f"belly: state={s['state']} pos={s['base_pos']} on_belly={s['on_belly']}")

# Trigger turn_around
post("/api/command/turn_around", {})
time.sleep(2)
save_img("06_standing_up")
time.sleep(3)
save_img("07_turning")

# Wait for idle
deadline = time.time() + 90
while time.time() < deadline:
    s = get("/api/state")
    if s["state"] == "idle":
        break
    time.sleep(0.5)
save_img("08_back_at_start")
s = get("/api/state")
print(f"back at start: state={s['state']} pos={s['base_pos']}")

print(f"frames: {OUT}")