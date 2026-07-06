"""Minimal logging setup. Optional W&B integration (no-op if not installed).

Use:
    from omnibrain.utils.logging import setup_logging
    setup_logging(run_name="train_franka")
"""

from __future__ import annotations

import logging
import os
import sys


def setup_logging(run_name: str | None = None, level: str = "INFO") -> logging.Logger:
    """Configure stdlib logging. W&B is opt-in via WANDB_MODE env var."""
    logger = logging.getLogger("omnibrain")
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    logger.addHandler(handler)

    if os.environ.get("WANDB_MODE", "disabled") not in ("disabled", "off", ""):
        try:
            import wandb  # noqa: F401

            if not wandb.run:
                wandb.init(project="omnibrain", name=run_name, config={"spec": "v0.2"})
        except ImportError:
            logger.warning("wandb requested but not installed; continuing without it")

    return logger


__all__ = ["setup_logging"]
