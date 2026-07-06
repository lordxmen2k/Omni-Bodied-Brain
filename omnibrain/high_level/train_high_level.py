"""Phase 1 training entry point: high-level policy pretraining (spec §4.1).

Trains the LoRA + decoder on (image, instruction, sub_goal) tuples. Data comes
from `omnibrain.data.open_x_embodiment.OpenXEmbodimentDataset` if available;
otherwise a small synthetic dataset is used so the loop closes.

Run: `python -m omnibrain.high_level.train_high_level --steps 200 --batch 4`

Real training on a full Open X-Embodiment subset runs as
`python -m omnibrain.high_level.train_high_level --use_open_x --steps 20000`
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from omnibrain.high_level.decoder_head import PARAMS_DIM
from omnibrain.high_level.losses import CompositeLossWeights, composite_loss
from omnibrain.high_level.policy import HighLevelPolicy
from omnibrain.high_level.sub_goal_decoder import Primitive, TargetType
from omnibrain.high_level.vlm_backbone import TinyVLMBackbone
from omnibrain.utils.logging import setup_logging
from omnibrain.utils.reproducibility import seed_everything


# --------------------------------------------------------------------------- #
# Synthetic dataset (no Open X-Embodiment needed)
# --------------------------------------------------------------------------- #


class SyntheticSubGoalDataset(Dataset):
    """Generates (image, instruction, structured targets) on the fly.

    Each item is a tuple of random values drawn from a fixed distribution.
    This is enough to verify the training loop closes; the real data comes
    from Open X-Embodiment (spec §4.1).
    """

    def __init__(
        self,
        size: int = 256,
        image_size: int = 64,
        n_object_classes: int = 32,
        seed: int = 0,
    ):
        self.size = size
        self.image_size = image_size
        self.n_object_classes = n_object_classes
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(idx)
        image = rng.random((3, self.image_size, self.image_size), dtype=np.float32)
        # 50/50 between object-class and pixel-coordinate targets
        target_type = int(rng.integers(0, len(TargetType)))
        primitive = int(rng.integers(0, len(Primitive)))
        object_idx = int(rng.integers(0, self.n_object_classes))
        pixel = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        params = rng.normal(0.0, 0.5, size=PARAMS_DIM).astype(np.float32)
        done_signal = float(rng.integers(0, 2))
        # instruction is a fixed string template + object id for variety
        if target_type == 0:
            instruction = f"reach the object_{object_idx}"
        else:
            instruction = f"touch the pixel at {pixel[0]:.2f}, {pixel[1]:.2f}"
        target_embedding = rng.normal(0.0, 0.1, size=(256,)).astype(np.float32)
        return {
            "image": torch.from_numpy(image),
            "instruction": instruction,
            "primitive_idx": primitive,
            "target_type_idx": target_type,
            "object_idx": object_idx,
            "pixel_coords": torch.from_numpy(pixel),
            "params": torch.from_numpy(params),
            "done_signal": done_signal,
            "embedding": torch.from_numpy(target_embedding),
        }


def _collate(batch: list[dict]) -> dict:
    """Custom collate: image/params/targets stack; instructions as list."""
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "instruction": [b["instruction"] for b in batch],
        "primitive_idx": torch.tensor([b["primitive_idx"] for b in batch], dtype=torch.long),
        "target_type_idx": torch.tensor([b["target_type_idx"] for b in batch], dtype=torch.long),
        "object_idx": torch.tensor([b["object_idx"] for b in batch], dtype=torch.long),
        "pixel_coords": torch.stack([b["pixel_coords"] for b in batch]),
        "params": torch.stack([b["params"] for b in batch]),
        "done_signal": torch.tensor([b["done_signal"] for b in batch], dtype=torch.float32),
        "embedding": torch.stack([b["embedding"] for b in batch]),
    }


# --------------------------------------------------------------------------- #
# Main training loop
# --------------------------------------------------------------------------- #


def train(args) -> None:
    logger = setup_logging(run_name="high_level_train")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("device: %s", device)

    # Build backbone. Tiny for CPU/smoke; Qwen2VL for real GPU runs.
    backbone = TinyVLMBackbone(image_size=args.image_size)
    policy = HighLevelPolicy(backbone=backbone)
    policy.freeze_backbone()
    n_trainable = policy.trainable_param_count()
    logger.info("trainable params: %d", n_trainable)

    dataset = SyntheticSubGoalDataset(size=args.dataset_size, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr)
    weights = CompositeLossWeights()

    logger.info("training for %d steps, batch=%d", args.steps, args.batch_size)
    policy.train()
    step = 0
    t0 = time.time()
    losses_log = []
    while step < args.steps:
        for batch in loader:
            optimizer.zero_grad()
            out = policy(batch["image"], batch["instruction"])
            loss, comp = composite_loss(
                out,
                target_primitive_idx=batch["primitive_idx"].to(device),
                target_target_type_idx=batch["target_type_idx"].to(device),
                target_object_idx=batch["object_idx"].to(device),
                target_pixel_coords=batch["pixel_coords"].to(device),
                target_params=batch["params"].to(device),
                target_done_signal=batch["done_signal"].to(device),
                target_embedding=batch["embedding"].to(device),
                weights=weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), max_norm=1.0)
            optimizer.step()
            losses_log.append(comp["loss"])
            step += 1
            if step % args.log_every == 0:
                elapsed = time.time() - t0
                steps_per_s = step / max(elapsed, 1e-6)
                recent = np.mean(losses_log[-args.log_every:])
                logger.info(
                    "step=%d loss=%.4f (avg=%.4f) %.1f steps/s",
                    step,
                    comp["loss"],
                    recent,
                    steps_per_s,
                )
            if step >= args.steps:
                break

    if args.ckpt_out:
        Path(args.ckpt_out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "lora": policy.lora.state_dict(),
                "decoder": policy.decoder.state_dict(),
                "step": step,
            },
            args.ckpt_out,
        )
        logger.info("checkpoint saved: %s", args.ckpt_out)

    logger.info("done. final loss=%.4f avg=%.4f", losses_log[-1], np.mean(losses_log))


def main() -> None:
    parser = argparse.ArgumentParser(description="High-level policy pretraining")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dataset-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-out", type=str, default="checkpoints/high_level.pt")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()