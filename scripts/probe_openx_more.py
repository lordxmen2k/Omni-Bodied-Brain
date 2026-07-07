"""Pull more samples from Open X-Embodiment to verify streaming.

Loads up to max_episodes episodes, yields each (image, instruction, sub_goal)
step. Logs first few samples to verify the pipeline.
"""
import sys

from omnibrain.data.open_x_embodiment import OpenXEmbodimentDataset


def main(argv: list[str]) -> int:
    n_eps = int(argv[1]) if len(argv) > 1 else 5
    src = OpenXEmbodimentDataset(max_episodes=n_eps, body="franka")
    samples: list = list(src)
    print(f"Total samples: {len(samples)}")
    for i, s in enumerate(samples[:8]):
        sg = s.sub_goal
        # SubGoal is a dataclass; access via attribute
        prim = getattr(sg, "primitive", "?")
        tt = getattr(sg, "target_type", "?")
        term = getattr(sg, "termination", "?")
        print(f"  S{i}: img={s.image.shape}, instr={s.instruction[:50]!r}, "
              f"sg={prim}/{tt}/{term}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
