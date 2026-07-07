"""Get server log to see the 500 error."""
import sys
print("getting 500 error body to see what's wrong...", flush=True)
import urllib.request
import urllib.error
try:
    resp = urllib.request.urlopen("http://localhost:8000/api/scene_image/franka", timeout=60)
    print("ok?", resp.read()[:200], flush=True)
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}", flush=True)
    print(f"body: {e.read()[:2000]}", flush=True)
