"""
checkpoint_utils.py — Checkpoint management utilities.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from src.common.logging_utils import get_logger

logger = get_logger(__name__)


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Optional[str]:
    """
    Find the most recent checkpoint directory.

    Returns the path to the latest checkpoint, or None if no checkpoints found.
    Supports both 'checkpoint-N' and 'last_checkpoint' formats.
    """
    cdir = Path(checkpoint_dir)
    if not cdir.exists():
        return None

    # HuggingFace checkpoint directories are named 'checkpoint-N'
    checkpoint_dirs = [
        d for d in cdir.iterdir()
        if d.is_dir() and re.match(r"checkpoint-\d+", d.name)
    ]

    if not checkpoint_dirs:
        logger.info(f"No checkpoints found in {cdir}")
        return None

    # Sort by step number
    checkpoint_dirs.sort(key=lambda d: int(re.search(r"\d+", d.name).group()))
    latest = checkpoint_dirs[-1]
    logger.info(f"Latest checkpoint found: {latest}")
    return str(latest)


def get_resume_checkpoint(
    checkpoint_dir: str | Path,
    resume_mode: str = "auto",
    explicit_path: Optional[str] = None,
) -> Optional[str]:
    """
    Determine the checkpoint path to resume from.

    Args:
        checkpoint_dir: directory containing checkpoints
        resume_mode: "auto" (latest), "none" (don't resume), or path to specific checkpoint
        explicit_path: explicit path override

    Returns:
        Path string to resume from, or None
    """
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            logger.info(f"Resuming from explicit checkpoint: {p}")
            return str(p)
        else:
            logger.warning(f"Explicit checkpoint path not found: {p}")
            return None

    if resume_mode == "none" or not resume_mode:
        return None

    if resume_mode == "auto":
        return find_latest_checkpoint(checkpoint_dir)

    # resume_mode might be a direct path
    p = Path(resume_mode)
    if p.exists():
        return str(p)

    return None


def save_training_args_snapshot(
    training_args_dict: dict,
    output_dir: str | Path,
    filename: str = "training_config.yaml",
) -> None:
    """Save training arguments as a YAML file in the output directory."""
    import yaml
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    with open(p / filename, "w", encoding="utf-8") as f:
        yaml.dump(training_args_dict, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Training config snapshot saved: {p / filename}")
