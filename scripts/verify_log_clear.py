import json, time, urllib.request

BASE = "http://127.0.0.1:8000/quadruped"


def post(p):
    urllib.request.urlopen(urllib.request.Request(f"{BASE}{p}", data=b"{}", headers={"Content-Type": "application/json"}), timeout=30).read()


def get(p):
    return json.loads(urllib.request.urlopen(f"{BASE}{p}", timeout=10).read())


def wait_state(targets, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        s = get("/api/state")
        if s["state"] in targets:
            return s
        time.sleep(0.3)
    return get("/api/state")


# Reset, start, wait for it to complete (idle or belly_down), then reset
post("/api/command/reset")
s = wait_state(["idle"], 10)
print(f"after first reset: log_len={len(s['log'])}")

post("/api/command/start")
s = wait_state(["belly_down"], 90)
print(f"after start: state={s['state']}, log_len={len(s['log'])}")

# Now reset — wait for it to complete
post("/api/command/reset")
s = wait_state(["idle"], 15)
print(f"after second reset: log_len={len(s['log'])}")
print(f"log: {s['log']}")