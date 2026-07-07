"""Debug joint range interpretation."""

import mujoco
xml = """<mujoco>
<worldbody>
<body name="b" pos="0 0 0">
  <joint name="j1" type="hinge" axis="0 1 0" limited="true" range="-3.14 3.14"/>
  <geom type="sphere" size="0.1" pos="0 0 0"/>
</body>
</worldbody>
</mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
print("joint range (rad):", m.jnt_range)
print("joint range (deg):", m.jnt_range * 180.0 / 3.14159)