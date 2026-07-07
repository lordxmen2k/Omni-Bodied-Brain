"""Collect Franka demos and report stats."""
import time
from omnibrain.data.franka_ik_demos import collect_franka_demos

t0 = time.time()
demos = collect_franka_demos(n_episodes=128, horizon=20, seed=42)
print(f"Collected {len(demos)} tuples in {time.time()-t0:.1f}s")
mag = sum(abs(d["action"]).mean() for d in demos) / len(demos)
print(f"Mean action magnitude: {mag:.4f}")
print(f"First 3 sub_goal targets:")
for d in demos[:3]:
    print(f"  target: {d['sub_goal_flat'][2:5]}")
print(f"First 3 actions:")
for d in demos[:3]:
    print(f"  action: {d['action']}")