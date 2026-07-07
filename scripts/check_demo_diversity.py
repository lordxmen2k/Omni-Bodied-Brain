"""Verify demo diversity."""
from omnibrain.data.franka_ik_demos import collect_franka_demos
demos = collect_franka_demos(n_episodes=128, horizon=20, seed=42)
# Group by target (every 20 tuples is one episode since horizon=20)
targets = set()
for i in range(0, len(demos), 20):
    target = tuple(demos[i]["sub_goal_flat"][2:5].round(3).tolist())
    targets.add(target)
print(f"Unique targets: {len(targets)}")
print(f"First 5 targets:")
for t in list(targets)[:5]:
    print(f"  {t}")
# Per-tuple stats
import numpy as np
actions = np.stack([d["action"] for d in demos])
print(f"\nAction stats:")
print(f"  shape: {actions.shape}")
print(f"  mean per-joint: {actions.mean(axis=0).round(4).tolist()}")
print(f"  std per-joint: {actions.std(axis=0).round(4).tolist()}")