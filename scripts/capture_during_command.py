"""Capture images DURING a running pick_up to see if intermediate states are visible."""
import subprocess
import time
import urllib.request
import json
import threading
import os

# Reset + start pick_up in background
def post(url, body=None):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())

# Reset
post("http://localhost:8000/api/command/reset")
time.sleep(0.3)

# Start pick_up in background thread
result = {}
def do_pickup():
    result["pickup"] = post("http://localhost:8000/api/command/pick_up")

t = threading.Thread(target=do_pickup)
t.start()

# Capture images at 100ms intervals for 10 seconds
out_dir = r"G:\AI_Research_Only\Robot Brain\omnibrain\test_frames"
os.makedirs(out_dir, exist_ok=True)
for i in range(100):
    time.sleep(0.1)  # 100ms between captures
    if not t.is_alive() and i > 10:
        break
    try:
        # Get state + image
        with urllib.request.urlopen("http://localhost:8000/api/state", timeout=2) as r:
            state = json.loads(r.read())
        with urllib.request.urlopen("http://localhost:8000/api/scene_image", timeout=2) as r:
            img = r.read()
        path = f"{out_dir}\\frame_{i:03d}.png"
        with open(path, "wb") as f:
            f.write(img)
        if i % 5 == 0:
            print(f"frame {i}: state={state['state']} ee={state['ee_pos'][:2] if 'ee_pos' in state else '?'} ball={state['ball_pos']} img_size={len(img)}")
    except Exception as e:
        print(f"frame {i} error: {e}")

t.join()
print(f"pickup result: {result.get('pickup')}")
print(f"saved frames to {out_dir}")
