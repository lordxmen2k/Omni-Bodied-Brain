"""Inspect Franka geometry: attachment_site position vs gripper link positions."""
import mujoco
from pathlib import Path

candidates = [
    Path(r"C:\Users\netge\mujoco_menagerie\franka_fr3\scene.xml"),
    Path(r"C:\Users\netge\mujoco_menagerie\franka_fr3\fr3.xml"),
]
xml = next((p for p in candidates if p.exists()), None)
print(f"XML path: {xml}")
model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

attach_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
print(f"attachment_site id={attach_id}, xpos={data.site_xpos[attach_id]}")

# Find which body hosts attachment_site
for b in range(model.nbody):
    for s in range(model.nsite):
        if model.site_bodyid[s] == b and s == attach_id:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
            print(f"  attached to body {b} ({name}), body xpos={data.xpos[b]}")
            break

# Print last few bodies
print("\nFranka last 15 body xpos:")
for i in range(max(0, model.nbody - 15), model.nbody):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}"
    print(f"  body[{i}] {name}: xpos={data.xpos[i].round(3).tolist()}")