"""Verify quadruped module imports and scene builds."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"G:\AI_Research_Only\Robot Brain\omnibrain")))
from omnibrain.dashboard import quadruped

# Build scene
model, data = quadruped.build_scene()
print(f"model nq={model.nq}, nu={model.nu}, njnt={model.njnt}, nbody={model.nbody}")

# Check qpos layout
print(f"qpos: {data.qpos}")
print(f"ctrl: {data.ctrl}")

# Check base body name
base_id = quadruped.mujoco.mj_name2id(model, quadruped.mujoco.mjtObj.mjOBJ_BODY, "base")
print(f"base body id={base_id}, xpos={data.xpos[base_id]}")

# Quick check on waypoints
print(f"ZIGZAG_WAYPOINTS: {quadruped.ZIGZAG_WAYPOINTS}")
print(f"START_XY={quadruped.START_XY}, FINISH_XY={quadruped.FINISH_XY}")
print(f"Path length: ~{sum(((quadruped.ZIGZAG_WAYPOINTS[i+1][0]-quadruped.ZIGZAG_WAYPOINTS[i][0])**2 + (quadruped.ZIGZAG_WAYPOINTS[i+1][1]-quadruped.ZIGZAG_WAYPOINTS[i][1])**2)**0.5 for i in range(len(quadruped.ZIGZAG_WAYPOINTS)-1)):.2f} m")
print("OK")