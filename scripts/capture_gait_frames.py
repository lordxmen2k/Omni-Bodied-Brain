"""Capture multiple frames during walk to verify leg cycling."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import time
import urllib.request
import json

OUT = Path(r"G:\AI_Research_Only\Robot Brain\omnibrain\logs\quadruped_gait_test")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8000/quadruped"

def post(p, d=None):
    body = json.dumps(d or {}).encode()
    req = urllib.request.Request(f"{BASE}{p}", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())

# Trigger start
print("Triggering START command...")
post("/api/command/start", {})

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 720})
    page.goto(f"{BASE}/")
    page.wait_for_timeout(2000)  # wait for first poll

    # Capture 8 frames over ~4 seconds (legs should cycle 2-3x)
    for i in range(8):
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / f"gait_{i:02d}.png"))
        print(f"frame {i} captured")

    browser.close()

# Reset
post("/api/command/reset", {})
print("reset done")