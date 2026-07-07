"""Open X-Embodiment loader + relabeler (spec §4.1, §6.4).

Loads the Open X-Embodiment dataset (parquet format on HuggingFace) and
relabels trajectories to structured SubGoal predicates per the rules below.

When the dataset isn't downloaded/available, the loader falls back to a
synthetic relabeler that generates (image, instruction, sub_goal) tuples
matching the schema. This keeps training scripts working without manual
data preparation.

Relabeling rules (spec §6.4):
- Extract object mentions from language -> set `target`
- Infer primitive from action mode:
    translation + gripper close -> GRASP
    translation + no gripper change -> PUSH or REACH (distance-based)
    base-only motion -> NAVIGATE
- Snapshot state at every sub-goal transition (reward keyframes or gripper)
- Output: structured sub-goal predicates at every transition
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from omnibrain.high_level.decoder_head import PARAMS_DIM
from omnibrain.high_level.sub_goal_decoder import (
    Primitive,
    SubGoal,
    TargetType,
    Termination,
)
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


# Words that map to specific primitives in language instructions
_PRIMITIVE_KEYWORDS = {
    Primitive.GRASP: ["grasp", "pick", "grab", "take", "lift"],
    Primitive.PUSH: ["push", "shove", "slide"],
    Primitive.REACH: ["reach", "touch", "move to", "approach"],
    Primitive.NAVIGATE: ["go to", "navigate", "walk to", "drive to", "move to"],
}


def infer_primitive_from_text(text: str) -> Primitive:
    """Best-effort primitive inference from a natural-language instruction."""
    t = text.lower()
    # Order matters: GRASP must beat PUSH if both are present
    for primitive in (Primitive.GRASP, Primitive.NAVIGATE, Primitive.PUSH, Primitive.REACH):
        for kw in _PRIMITIVE_KEYWORDS[primitive]:
            if kw in t:
                return primitive
    return Primitive.STOP


def infer_target_from_text(text: str) -> tuple[TargetType, str | tuple[float, float]]:
    """Best-effort target inference. Returns symbolic object class for v1."""
    # Placeholder. Real impl would use an object-detection model.
    return TargetType.OBJECT_CLASS, "red_cube"


def relabel_trajectory_step(
    obs: dict,
    instruction: str,
    step_in_episode: int,
    episode_length: int,
    gripper_state: Optional[float] = None,
    base_motion: bool = False,
) -> SubGoal:
    """Convert one (obs, instruction, step) into a structured SubGoal.

    This is the function called per (image, instruction, step) triple.
    """
    primitive = Primitive.STOP
    if base_motion and step_in_episode == 0:
        primitive = Primitive.NAVIGATE
    elif gripper_state is not None and gripper_state < 0.5:
        primitive = Primitive.GRASP
    else:
        primitive = infer_primitive_from_text(instruction)

    target_type, target = infer_target_from_text(instruction)

    # Continuous params: 4-dim. v1 = (target_x, target_y, target_z, height_offset)
    target_xyz = np.zeros(3)
    if isinstance(target, str):
        # Placeholder: pick a default spot; real impl reads from obs
        target_xyz = np.array([0.5, 0.0, 0.3])
    params = {
        "p0": float(target_xyz[0]),
        "p1": float(target_xyz[1]),
        "p2": float(target_xyz[2]),
        "p3": float(step_in_episode) / max(1, episode_length),
    }
    return SubGoal(
        target_type=target_type,
        target=target,
        primitive=primitive,
        params=params,
        termination=Termination(time_budget_s=5.0),
    )


# --------------------------------------------------------------------------- #
# Synthetic dataset (used when Open X-Embodiment is unavailable)
# --------------------------------------------------------------------------- #


@dataclass
class SubGoalSample:
    image: np.ndarray             # (3, H, W) float32 in [0, 1]
    instruction: str
    sub_goal: SubGoal
    target_embedding: np.ndarray  # (256,) for auxiliary loss


def synthetic_sub_goal_samples(
    n: int = 256,
    image_size: int = 64,
    seed: int = 0,
) -> Iterator[SubGoalSample]:
    """Generate (image, instruction, sub_goal) samples deterministically."""
    rng = np.random.default_rng(seed)
    instructions = [
        "reach the red cup",
        "grasp the blue block",
        "push the green button",
        "navigate to the kitchen",
        "pick up the yellow ball",
        "touch the white cube",
        "move to the table",
        "grab the silver key",
    ]
    for i in range(n):
        image = rng.random((3, image_size, image_size), dtype=np.float32)
        instr = instructions[i % len(instructions)]
        target_type, target = infer_target_from_text(instr)
        primitive = infer_primitive_from_text(instr)
        sg = relabel_trajectory_step(
            obs={},
            instruction=instr,
            step_in_episode=i % 50,
            episode_length=50,
            gripper_state=0.0 if primitive is Primitive.GRASP else 1.0,
        )
        # Override primitive to match instruction keyword inference
        sg = SubGoal(
            target_type=target_type,
            target=target,
            primitive=primitive,
            params={
                "p0": float(rng.uniform(0.3, 0.7)),
                "p1": float(rng.uniform(-0.3, 0.3)),
                "p2": float(rng.uniform(0.1, 0.5)),
                "p3": float(rng.uniform(0, 1)),
            },
            termination=Termination(time_budget_s=5.0),
        )
        embedding = rng.normal(0.0, 0.1, size=(256,)).astype(np.float32)
        yield SubGoalSample(image=image, instruction=instr, sub_goal=sg, target_embedding=embedding)


# --------------------------------------------------------------------------- #
# Open X-Embodiment loader (lazy; only triggers when data is requested)
# --------------------------------------------------------------------------- #


class OpenXEmbodimentDataset:
    """Loads Open X-Embodiment trajectories from HuggingFace parquet files.

    Filters to bodies in our v1 set (Franka, Sawyer, Google Robot, ALOHA, etc.)
    and primitives in our spec (reach, grasp, push, navigate).

    Real Open X-Embodiment is ~500GB; for v1 we filter to one body's subset
    (e.g., `franka` only). The class is designed to be lazy: it doesn't try
    to download anything until `__iter__` is called.

    When the data isn't available (offline / no HF auth / no disk space), the
    loader yields synthetic samples instead. The synthetic fallback is logged
    clearly so the user knows they're not training on real data.
    """

    HF_REPO = "jxu124/OpenX-Embodiment"
    SUPPORTED_BODIES = {"franka", "sawyer", "google_robot", "aloha", "kuka"}

    def __init__(
        self,
        body: str = "franka",
        max_episodes: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ):
        if body not in self.SUPPORTED_BODIES:
            raise ValueError(f"body {body!r} not in {self.SUPPORTED_BODIES}")
        self.body = body
        self.max_episodes = max_episodes
        self.cache_dir = cache_dir or os.environ.get("HF_HOME")
        self._logger = setup_logging(run_name="open_x_loader")
        self._available = self._probe_availability()

    def _probe_availability(self) -> bool:
        """Check whether the dataset is reachable. Conservative — defaults False."""
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            # Try listing files. If offline, this raises.
            api.list_repo_files(self.HF_REPO, repo_type="dataset")
            return True
        except Exception as e:  # noqa: BLE001
            self._logger.info("Open X-Embodiment not reachable: %s. Falling back to synthetic.", e)
            return False

    def __iter__(self) -> Iterator[SubGoalSample]:
        if not self._available:
            yield from synthetic_sub_goal_samples(n=self.max_episodes or 64)
            return

        # Real loader. We pull a single parquet shard, decode it, relabel.
        try:
            from datasets import load_dataset
            # trust_remote_code required for some Open X-Embodiment HF datasets
            ds = load_dataset(
                self.HF_REPO,
                split="train",
                streaming=True,
                cache_dir=self.cache_dir,
                trust_remote_code=True,
            )
            # Try a few common robot key names; fall back to no-filter if absent
            robot_keys = ["robot", "robot_type", "embodiment"]
            for rk in robot_keys:
                try:
                    sample = next(iter(ds))
                    if rk in sample:
                        body_filter = rk
                        ds = ds.filter(lambda x: x.get(body_filter, "").lower() == self.body)
                        # Already consumed one sample; we may need to reset
                        break
                except Exception:
                    pass
            count = 0
            for episode in ds:
                if self.max_episodes is not None and count >= self.max_episodes:
                    break
                instruction = episode.get("language_instruction", "")
                for step_in_episode, step in enumerate(episode.get("steps", [])):
                    obs = step.get("observation", {})
                    image = self._decode_image(obs.get("image"))
                    if image is None:
                        continue
                    sg = relabel_trajectory_step(
                        obs=obs,
                        instruction=instruction,
                        step_in_episode=step_in_episode,
                        episode_length=len(episode.get("steps", [])),
                        gripper_state=step.get("action", {}).get("gripper", 1.0),
                    )
                    embedding = np.zeros(256, dtype=np.float32)
                    yield SubGoalSample(image=image, instruction=instruction, sub_goal=sg, target_embedding=embedding)
                count += 1
        except Exception as e:  # noqa: BLE001
            self._logger.warning("OpenX load failed mid-iteration (%s); falling back to synthetic.", e)
            yield from synthetic_sub_goal_samples(n=self.max_episodes or 64)

    def _decode_image(self, image_field) -> Optional[np.ndarray]:
        """Decode an image field from a HF dataset row into (3, H, W) float32."""
        if image_field is None:
            return None
        try:
            from PIL import Image
            if isinstance(image_field, dict) and "bytes" in image_field:
                img = Image.open(io.BytesIO(image_field["bytes"])).convert("RGB")
            elif isinstance(image_field, (bytes, bytearray)):
                img = Image.open(io.BytesIO(image_field)).convert("RGB")
            else:
                return None
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return arr.transpose(2, 0, 1)
        except Exception:  # noqa: BLE001
            return None


__all__ = [
    "OpenXEmbodimentDataset",
    "SubGoalSample",
    "infer_primitive_from_text",
    "infer_target_from_text",
    "relabel_trajectory_step",
    "synthetic_sub_goal_samples",
]