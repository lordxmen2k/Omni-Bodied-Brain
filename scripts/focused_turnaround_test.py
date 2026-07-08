"""Focused turn_around test with full debug log."""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8000/quadruped"


def post(p):
    urllib.request.urlopen(
        urllib.request.Request(f"{BASE}{p}", data=b"{}", headers={"Content-Type": "application/json"}),
        timeout=30,
    ).read()


def get(p):
    return json.loads(urllib.request.urlopen(f"{BASE}{p}", timeout=10).read())


def wait(targets, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        s = get("/api/state")
        if s["state"] in targets:
            return s
        time.sleep(0.5)
    return get("/api/state")


post("/api/command/reset")
wait(["idle"])
print("reset done")

post("/api/command/start")
s = wait(["belly_down"], timeout=90)
print(f"after start: pos={s['base_pos']} state={s['state']}")

post("/api/command/turn_around")
s = wait(["idle"], timeout=120)
print(f"after turn_around: pos={s['base_pos']} state={s['state']} facing_forward={s['facing_forward']}")

print()
print("LOG:")
for line in s["log"]:
    print(f"  {line}")