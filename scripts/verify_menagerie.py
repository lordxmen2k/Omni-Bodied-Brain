"""Verify Menagerie integration: confirm all 5 envs use real models.

Run: python scripts/verify_menagerie.py

For each of the 5 bodies, loads the env and checks whether it picked up the
real Menagerie MJCF or fell back to a built-in 2-link/etc.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omnibrain.environments.arm_env import FrankaReachEnv
from omnibrain.environments.humanoid_env import HumanoidWalkEnv
from omnibrain.environments.quadruped_env import QuadrupedWalkEnv
from omnibrain.environments.mobile_manipulator_env import MobileManipulatorReachEnv
from omnibrain.environments.wheeled_env import WheeledNavEnv


BODIES = [
    ("franka (Fr3)", FrankaReachEnv, {}),
    ("humanoid (H1)", HumanoidWalkEnv, {}),
    ("quadruped (Go1)", QuadrupedWalkEnv, {}),
    ("mobile_manipulator (Fetch)", MobileManipulatorReachEnv, {}),
    ("wheeled (TurtleBot)", WheeledNavEnv, {}),
]


def main():
    print("=== Menagerie integration check ===\n")
    print(f"MENAGERIE path: {Path.home() / 'mujoco_menagerie'}")
    print(f"  Exists: {(Path.home() / 'mujoco_menagerie').exists()}\n")

    real_count = 0
    fallback_count = 0
    for name, Cls, kw in BODIES:
        env = Cls(**kw)
        env.reset(seed=0)
        is_fallback = getattr(env, "_using_fallback", False)
        n_actuators = env.model.nu
        n_joints = env.model.njnt
        body_name = "FALLBACK (built-in)" if is_fallback else "REAL (Menagerie)"
        status = "✓" if not is_fallback else "~"
        if not is_fallback:
            real_count += 1
        else:
            fallback_count += 1
        print(f"{status} {name:30s} → {body_name:25s} (nu={n_actuators}, njnt={n_joints})")
        env.close()

    print(f"\n{real_count}/5 bodies loaded with real Menagerie models")
    print(f"{fallback_count}/5 bodies using fallback (built-in) bodies")
    if fallback_count > 0:
        print("  (Fallback bodies still work; install Menagerie paths to upgrade.)")


if __name__ == "__main__":
    main()