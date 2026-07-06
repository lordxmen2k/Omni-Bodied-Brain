"""Reproducibility utilities (spec §6.6).

Single source of truth: every script that runs an experiment should call
`seed_everything(SEED)` first.
"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int | None = None, deterministic: bool = True) -> int:
    """Seed Python, NumPy, and (if available) PyTorch + CUDA.

    Returns the resolved seed.
    """
    if seed is None:
        seed = int(os.environ.get("MASTER_SEED", "0"))
    else:
        os.environ["MASTER_SEED"] = str(seed)

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except ImportError:
        pass

    return seed


__all__ = ["seed_everything"]
