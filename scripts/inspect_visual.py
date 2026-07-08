import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"G:\AI_Research_Only\Robot Brain\omnibrain")))
from omnibrain.dashboard import quadruped
spec = quadruped.mujoco.MjSpec.from_file(str(quadruped.GO2_XML))
print("visual type:", type(spec.visual))
print("dir (filtered):", [x for x in dir(spec.visual) if not x.startswith('_')])
# Try setting
try:
    spec.visual.offwidth = 1280
    print("set ok")
except Exception as e:
    print(f"set failed: {e}")
# Try alternative: pass to model compile
m = spec.compile()
print("model.vis:", m.vis)
print("model visual global offwidth:", m.vis.global_.offwidth)
print("model global attributes:", [x for x in dir(m.vis.global_) if not x.startswith('_')])